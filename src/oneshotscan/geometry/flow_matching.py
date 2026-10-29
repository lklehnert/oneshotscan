"""RGB-conditioned flow matching over page coordinates and aspect ratio."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _validate_state(xy, log_aspect, time):
    if (
        xy.ndim != 4
        or xy.shape[1] != 2
        or min(xy.shape[-2:]) < 2
        or log_aspect.shape != (len(xy),)
        or time.shape != (len(xy),)
        or xy.device != log_aspect.device
        or xy.device != time.device
        or not torch.is_floating_point(xy)
        or not torch.isfinite(xy).all()
        or not torch.isfinite(log_aspect).all()
        or not torch.isfinite(time).all()
        or torch.any((time < 0) | (time > 1))
    ):
        raise ValueError(
            "Flow states require finite batched maps, aspect and time in [0, 1]"
        )


def conditional_path(target_xy, target_aspect, noise_xy, noise_aspect, time):
    """Sample the straight conditional path and its exact target velocity."""
    _validate_state(target_xy, target_aspect, time)

    if noise_xy.shape != target_xy.shape or noise_aspect.shape != target_aspect.shape:
        raise ValueError("Noise and target geometry must have matching shapes")

    if (
        noise_xy.device != target_xy.device
        or noise_aspect.device != target_xy.device
        or not torch.isfinite(noise_xy).all()
        or not torch.isfinite(noise_aspect).all()
    ):
        raise ValueError("Noise must be finite and on the target device")

    spatial_time = time[:, None, None, None]
    state_xy = noise_xy * (1 - spatial_time) + target_xy * spatial_time
    state_aspect = noise_aspect * (1 - time) + target_aspect * time
    return state_xy, state_aspect, target_xy - noise_xy, target_aspect - noise_aspect


def geometry_noise(batch, grid_hw, *, device, dtype, generator=None):
    """Correlated Gaussian geometry noise with a full-rank fine component."""
    if not isinstance(batch, int) or batch < 1 or min(grid_hw) < 2:
        raise ValueError("Geometry noise needs a positive batch and a 2D grid")

    coarse = torch.randn(
        (batch, 2, 4, 4), device=device, dtype=dtype, generator=generator
    )
    fine = torch.randn(
        (batch, 2, *grid_hw), device=device, dtype=dtype, generator=generator
    )
    xy = 0.8 * F.interpolate(coarse, size=grid_hw, mode="bicubic", align_corners=False)
    xy = xy + 0.1 * fine
    aspect = torch.randn((batch,), device=device, dtype=dtype, generator=generator)
    return xy, aspect


def normalized_source_xy(points, image_hw):
    """Pixel centers to the align_corners=False sampling convention."""
    scale = points.new_tensor(image_hw[::-1])
    return (points + 0.5) * (2 / scale) - 1


def source_pixel_xy(points, image_hw):
    scale = points.new_tensor(image_hw[::-1])
    return (points + 1) * (scale / 2) - 0.5


def sample_photo_features(features, state_xy, image_hw, *, stride=8):
    """Respect the pixel centers of padded odd-kernel strided convolutions."""
    coordinates = state_xy.permute(0, 2, 3, 1)
    pixels = source_pixel_xy(coordinates, image_hw)
    indices = pixels / stride
    grid = normalized_source_xy(indices, features.shape[-2:])
    return F.grid_sample(
        features, grid, mode="bilinear", padding_mode="border", align_corners=False
    )


class _ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value):
        return value + self.layers(value)


class _ConditionedBlock(nn.Module):
    def __init__(self, channels, embedding):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.modulation = nn.Linear(embedding, channels * 2)
        self.layers = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value, condition):
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        normalized = self.norm(value) * (1 + scale[..., None, None])
        normalized = normalized + shift[..., None, None]
        return value + self.layers(normalized)


class GeometryFlow(nn.Module):
    """A trainable conditional vector field; all modules start from scratch.

    State maps contain source coordinates, indexed by paper coordinates. ODE
    time describes a probability path over maps; it does not certify that an
    individual sampled page mapping is injective or physically developable.
    """

    def __init__(self, *, width=48, embedding=128, condition_channels=48):
        super().__init__()

        if any(
            value < 16 or value % 8 for value in (width, embedding, condition_channels)
        ):
            raise ValueError("Flow channel dimensions must be multiples of eight >=16")

        self.config = {
            "width": width,
            "embedding": embedding,
            "condition_channels": condition_channels,
        }
        self.photo_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            _ResidualBlock(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            _ResidualBlock(64),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            _ResidualBlock(128),
            nn.Conv2d(128, condition_channels, 1),
        )
        self.condition = nn.Sequential(
            nn.Linear(condition_channels * 16 + 33, embedding),
            nn.SiLU(),
            nn.Linear(embedding, embedding),
        )
        self.input = nn.Conv2d(condition_channels + 5, width, 3, padding=1)
        self.first = _ConditionedBlock(width, embedding)
        self.down_first = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.second = _ConditionedBlock(width * 2, embedding)
        self.down_second = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.third = _ConditionedBlock(width * 4, embedding)
        self.up_second = nn.Conv2d(width * 6, width * 2, 3, padding=1)
        self.fourth = _ConditionedBlock(width * 2, embedding)
        self.up_first = nn.Conv2d(width * 3, width, 3, padding=1)
        self.fifth = _ConditionedBlock(width, embedding)
        self.velocity_xy = nn.Conv2d(width, 2, 3, padding=1)
        self.velocity_aspect = nn.Sequential(
            nn.Linear(width * 4 + embedding, embedding),
            nn.SiLU(),
            nn.Linear(embedding, 1),
        )
        nn.init.zeros_(self.velocity_xy.weight)
        nn.init.zeros_(self.velocity_xy.bias)
        nn.init.zeros_(self.velocity_aspect[-1].weight)
        nn.init.zeros_(self.velocity_aspect[-1].bias)

    def encode_photo(self, photo):
        if photo.ndim != 4 or photo.shape[1] != 3 or min(photo.shape[-2:]) < 32:
            raise ValueError("Flow conditioning requires a batched RGB photograph")

        return self.photo_encoder(photo)

    def velocity(self, features, image_hw, xy, log_aspect, time):
        _validate_state(xy, log_aspect, time)
        batch, _, height, width = xy.shape
        frequencies = torch.exp(torch.linspace(0, math.log(1000), 16, device=xy.device))
        phase = time[:, None] * frequencies[None] * math.pi
        time_features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        pooled = F.adaptive_avg_pool2d(features, (4, 4)).flatten(1)
        condition = self.condition(
            torch.cat((pooled, time_features, log_aspect[:, None]), dim=-1)
        )
        local = sample_photo_features(features, xy, image_hw)
        v, u = torch.meshgrid(
            torch.linspace(-1, 1, height, device=xy.device, dtype=xy.dtype),
            torch.linspace(-1, 1, width, device=xy.device, dtype=xy.dtype),
            indexing="ij",
        )
        material = torch.stack((u, v), dim=0).expand(batch, -1, -1, -1)
        aspect_map = log_aspect[:, None, None, None].expand(-1, 1, height, width)
        value = self.input(torch.cat((xy, material, aspect_map, local), dim=1))
        first = self.first(value, condition)
        second = self.second(self.down_first(first), condition)
        third = self.third(self.down_second(second), condition)
        up = F.interpolate(
            third, size=second.shape[-2:], mode="bilinear", align_corners=False
        )
        up = self.fourth(self.up_second(torch.cat((up, second), dim=1)), condition)
        up = F.interpolate(
            up, size=first.shape[-2:], mode="bilinear", align_corners=False
        )
        up = self.fifth(self.up_first(torch.cat((up, first), dim=1)), condition)
        aspect_features = torch.cat((third.mean(dim=(-2, -1)), condition), dim=-1)
        return self.velocity_xy(up), self.velocity_aspect(aspect_features)[:, 0]

    def forward(self, photo, xy, log_aspect, time):
        features = self.encode_photo(photo)
        return self.velocity(features, photo.shape[-2:], xy, log_aspect, time)


def matching_loss(predicted_xy, predicted_aspect, target_xy, target_aspect):
    if (
        predicted_xy.shape != target_xy.shape
        or predicted_aspect.shape != target_aspect.shape
    ):
        raise ValueError("Predicted and target flow velocities must match")

    spatial = F.mse_loss(predicted_xy, target_xy)
    aspect = F.mse_loss(predicted_aspect, target_aspect)
    return spatial + 0.1 * aspect, {
        "map_velocity_mse": spatial,
        "aspect_velocity_mse": aspect,
    }


@torch.no_grad()
def sample_geometry(model, photo, *, grid_hw=(177, 121), steps=32, seed=1741):
    """Integrate a fixed seeded geometry hypothesis with the second-order Heun method."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Geometry sampling needs a positive integration step count")

    features = model.encode_photo(photo)
    generator = torch.Generator(device=photo.device).manual_seed(seed)
    xy, aspect = geometry_noise(
        len(photo), grid_hw, device=photo.device, dtype=photo.dtype, generator=generator
    )
    delta = 1.0 / steps

    for index in range(steps):
        time = photo.new_full((len(photo),), index / steps)
        velocity_xy, velocity_aspect = model.velocity(
            features, photo.shape[-2:], xy, aspect, time
        )
        next_xy = xy + delta * velocity_xy
        next_aspect = aspect + delta * velocity_aspect
        next_time = photo.new_full((len(photo),), (index + 1) / steps)
        corrected_xy, corrected_aspect = model.velocity(
            features, photo.shape[-2:], next_xy, next_aspect, next_time
        )
        xy = xy + delta * (velocity_xy + corrected_xy) / 2
        aspect = aspect + delta * (velocity_aspect + corrected_aspect) / 2

    if not torch.isfinite(xy).all() or not torch.isfinite(aspect).all():
        raise ValueError("The sampled geometry is nonfinite")

    return xy, aspect
