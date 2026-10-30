"""Selective diagonal-state propagation for photograph geometry."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def affine_prefix(decay, increment):
    """Compute inclusive affine composition with linear work and logarithmic depth."""
    if decay.shape != increment.shape or decay.ndim != 3:
        raise ValueError("Affine scan needs matching batch, length, channel tensors")

    length = decay.shape[1]

    if length < 1:
        raise ValueError("An affine sequence cannot be empty")

    if length == 1:
        return decay, increment

    if length % 2:
        decay = torch.cat((decay, torch.ones_like(decay[:, :1])), dim=1)
        increment = torch.cat((increment, torch.zeros_like(increment[:, :1])), dim=1)

    even_decay, odd_decay = decay[:, 0::2], decay[:, 1::2]
    even_increment, odd_increment = increment[:, 0::2], increment[:, 1::2]
    pair_decay, pair_increment = affine_prefix(
        odd_decay * even_decay,
        odd_increment + odd_decay * even_increment,
    )
    previous_decay = torch.cat(
        (torch.ones_like(pair_decay[:, :1]), pair_decay[:, :-1]), dim=1
    )
    previous_increment = torch.cat(
        (torch.zeros_like(pair_increment[:, :1]), pair_increment[:, :-1]), dim=1
    )
    prefix_decay = torch.stack(
        (even_decay * previous_decay, pair_decay), dim=2
    ).flatten(1, 2)
    prefix_increment = torch.stack(
        (even_increment + even_decay * previous_increment, pair_increment), dim=2
    ).flatten(1, 2)
    return prefix_decay[:, :length], prefix_increment[:, :length]


def raster_routes(field):
    if field.ndim != 4:
        raise ValueError("Raster propagation expects batch, height, width, channels")

    rows = field.flatten(1, 2)
    columns = field.transpose(1, 2).flatten(1, 2)
    return torch.stack((rows, columns, rows.flip(1), columns.flip(1)), dim=1)


def merge_routes(routes, height, width):
    batch, directions, length, channels = routes.shape

    if directions != 4 or length != height * width:
        raise ValueError("Four complete raster routes are required")

    row_forward = routes[:, 0].reshape(batch, height, width, channels)
    column_forward = routes[:, 1].reshape(batch, width, height, channels)
    row_reverse = routes[:, 2].flip(1).reshape(batch, height, width, channels)
    column_reverse = routes[:, 3].flip(1).reshape(batch, width, height, channels)
    return (
        row_forward
        + column_forward.transpose(1, 2)
        + row_reverse
        + column_reverse.transpose(1, 2)
    ) / 4


def interpolation_matrix(source, destination, *, device, dtype):
    if source < 2 or destination < 2:
        raise ValueError("Interpolation dimensions must be at least two")

    positions = torch.linspace(0, source - 1, destination, device=device, dtype=dtype)
    indices = torch.arange(source, device=device, dtype=dtype)
    return (1 - (positions[:, None] - indices[None]).abs()).clamp_min(0)


def resize_field(field, output_hw):
    """Align corners with fixed matrix products and deterministic CUDA gradients."""
    height, width = field.shape[-2:]
    vertical = interpolation_matrix(
        height, output_hw[0], device=field.device, dtype=field.dtype
    )
    horizontal = interpolation_matrix(
        width, output_hw[1], device=field.device, dtype=field.dtype
    )
    return vertical @ field @ horizontal.T


class CrossRasterState(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.normalize = nn.LayerNorm(width)
        self.project = nn.Linear(width, width * 4)
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.log_rate = nn.Parameter(torch.zeros(4, width))
        self.skip = nn.Parameter(torch.ones(4, width))
        self.delta_bias = nn.Parameter(torch.full((4, width), -3.0))
        self.output_normalize = nn.LayerNorm(width)
        self.output = nn.Linear(width, width)
        self.state_scale = nn.Parameter(torch.full((width,), 0.1))
        self.feed_normalize = nn.LayerNorm(width)
        self.feed = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(),
            nn.Linear(width * 4, width),
        )
        self.feed_scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, field):
        batch, height, width, channels = field.shape
        values, delta, input_weight, output_weight = self.project(
            self.normalize(field)
        ).chunk(4, dim=-1)
        values = F.silu(self.local(values.permute(0, 3, 1, 2))).permute(0, 2, 3, 1)
        values = raster_routes(values)
        delta = F.softplus(raster_routes(delta) + self.delta_bias[None, :, None])
        decay = torch.exp(-delta * self.log_rate.exp()[None, :, None])
        increment = delta * raster_routes(input_weight).tanh() * values
        _, states = affine_prefix(
            decay.reshape(batch * 4, height * width, channels),
            increment.reshape(batch * 4, height * width, channels),
        )
        outputs = (
            raster_routes(output_weight).tanh()
            * states.reshape(batch, 4, height * width, channels)
            + self.skip[None, :, None] * values
        )
        merged = merge_routes(outputs, height, width)
        field = field + self.state_scale * self.output(self.output_normalize(merged))
        return field + self.feed_scale * self.feed(self.feed_normalize(field))


@dataclass(frozen=True)
class StateGeometryConfig:
    width: int = 256
    depth: int = 12
    patch: int = 8
    grid_hw: tuple = (89, 61)
    checkpoint_blocks: bool = True

    def __post_init__(self):
        if self.width < 8 or self.depth < 1 or self.patch < 1:
            raise ValueError("Positive state geometry dimensions are required")

        if len(self.grid_hw) != 2 or min(self.grid_hw) < 2:
            raise ValueError(
                "The complete geometry grid needs at least two nodes per side"
            )


class StateGeometry(nn.Module):
    def __init__(self, config=StateGeometryConfig()):
        super().__init__()
        self.config = config
        self.stem = nn.Conv2d(5, config.width, config.patch, stride=config.patch)
        self.blocks = nn.ModuleList(
            CrossRasterState(config.width) for _ in range(config.depth)
        )
        self.normalize = nn.LayerNorm(config.width)
        self.geometry = nn.Sequential(
            nn.Conv2d(config.width, config.width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(config.width, 2, 1),
        )
        self.aspect = nn.Sequential(
            nn.Linear(config.width * 16, config.width),
            nn.GELU(),
            nn.Linear(config.width, 1),
        )
        nn.init.zeros_(self.geometry[-1].weight)
        nn.init.zeros_(self.geometry[-1].bias)
        nn.init.zeros_(self.aspect[-1].weight)
        nn.init.zeros_(self.aspect[-1].bias)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("Geometry inference accepts batch RGB photographs only")

        batch, _, height, width = image.shape
        divisor = self.config.patch * 4

        if min(height, width) < divisor or height % divisor or width % divisor:
            raise ValueError("Image dimensions must be divisible by four patches")

        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=image.device, dtype=image.dtype),
            torch.linspace(-1, 1, width, device=image.device, dtype=image.dtype),
            indexing="ij",
        )
        position = torch.stack((x, y))[None].expand(batch, -1, -1, -1)
        field = self.stem(torch.cat((image * 2 - 1, position), dim=1))
        field = field.permute(0, 2, 3, 1)

        for block in self.blocks:
            if self.training and self.config.checkpoint_blocks:
                field = checkpoint(block, field, use_reentrant=False)
            else:
                field = block(field)

        field = self.normalize(field).permute(0, 3, 1, 2)
        grid = resize_field(self.geometry(field), self.config.grid_hw)
        y, x = torch.meshgrid(
            torch.linspace(-0.7, 0.7, self.config.grid_hw[0], device=image.device),
            torch.linspace(-0.7, 0.7, self.config.grid_hw[1], device=image.device),
            indexing="ij",
        )
        grid = grid + torch.stack((x, y))[None]
        rows, columns = field.shape[-2:]
        pooled = field.reshape(batch, self.config.width, 4, rows // 4, 4, columns // 4)
        pooled = pooled.mean(dim=(3, 5)).flatten(1)
        return {"grid": grid, "log_aspect": self.aspect(pooled).squeeze(1)}

    def configuration(self):
        return asdict(self.config)
