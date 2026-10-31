"""Clean-coordinate denoising with spatial RGB feedback.

A current map proposes source locations for local image features. Cross-attention
also exposes the full image to the denoiser. All image features are learned from
scratch. The coordinate-denoising and dynamic-conditioning ideas are described
by Zhang et al., https://arxiv.org/abs/2505.21975.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


COORDINATE_DIFFUSION_SCHEMA = "oneshotscan-coordinate-endpoint-denoising-v1"


@dataclass(frozen=True)
class CoordinateDiffusionConfig:
    image_edge: int = 640
    width: int = 32
    grid_hw: tuple[int, int] = (89, 61)
    diffusion_steps: int = 1000

    def __post_init__(self):
        if (
            type(self.image_edge) is not int
            or self.image_edge < 64
            or self.image_edge % 16
            or type(self.width) is not int
            or self.width < 8
            or self.width % 8
            or not isinstance(self.grid_hw, (tuple, list))
            or len(self.grid_hw) != 2
            or any(type(value) is not int or value < 9 for value in self.grid_hw)
            or type(self.diffusion_steps) is not int
            or self.diffusion_steps < 2
        ):
            raise ValueError(
                "Valid image, channel, material-grid and time sizes are required"
            )

        object.__setattr__(self, "grid_hw", tuple(self.grid_hw))


def material_grid(height, width, *, device=None, dtype=torch.float32):
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, height, device=device, dtype=dtype),
        torch.linspace(-1, 1, width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((x, y), dim=0)[None]


def bilinear_feature_sample(features, normalized_grid):
    """Sample with zero padding using gather operations and explicit weights.

    This avoids the CUDA grid-sampler backward kernel, which does not support
    strict deterministic training. Gradients reach features and grid coordinates.
    """
    if (
        features.ndim != 4
        or normalized_grid.ndim != 4
        or normalized_grid.shape[1] != 2
        or features.shape[0] != normalized_grid.shape[0]
        or features.device != normalized_grid.device
        or features.dtype != normalized_grid.dtype
    ):
        raise ValueError(
            "Matching batched features and two-channel coordinates are required"
        )

    batch, channels, height, width = features.shape
    target_hw = normalized_grid.shape[-2:]
    x = (normalized_grid[:, 0] + 1) * ((width - 1) / 2)
    y = (normalized_grid[:, 1] + 1) * ((height - 1) / 2)
    lower_x, lower_y = x.floor(), y.floor()
    fraction_x, fraction_y = x - lower_x, y - lower_y
    flattened = features.reshape(batch, channels, -1)
    result = features.new_zeros((batch, channels, *target_hw))

    for offset_y in (0, 1):
        source_y = lower_y + offset_y
        weight_y = fraction_y if offset_y else 1 - fraction_y

        for offset_x in (0, 1):
            source_x = lower_x + offset_x
            weight_x = fraction_x if offset_x else 1 - fraction_x
            supported = (
                (source_x >= 0)
                & (source_x < width)
                & (source_y >= 0)
                & (source_y < height)
            )
            indices = (
                source_y.clamp(0, height - 1).long() * width
                + source_x.clamp(0, width - 1).long()
            )
            gathered = torch.gather(
                flattened,
                2,
                indices.reshape(batch, 1, -1).expand(-1, channels, -1),
            ).reshape(batch, channels, *target_hw)
            weights = weight_x * weight_y * supported.to(features.dtype)
            result = result + gathered * weights[:, None]

    return result


def _linear_weights(source_count, target_count):
    if source_count == 1:
        return torch.ones(target_count, 1)

    positions = torch.linspace(0, source_count - 1, target_count)
    lower = positions.floor().long().clamp(max=source_count - 2)
    fraction = positions - lower
    weights = torch.zeros(target_count, source_count)
    rows = torch.arange(target_count)
    weights[rows, lower] = 1 - fraction
    weights[rows, lower + 1] = fraction
    return weights


class FixedLinearResize(nn.Module):
    def __init__(self, source_hw, target_hw):
        super().__init__()
        self.register_buffer("rows", _linear_weights(source_hw[0], target_hw[0]))
        self.register_buffer("columns", _linear_weights(source_hw[1], target_hw[1]))

    def forward(self, value):
        return torch.matmul(torch.matmul(self.rows, value), self.columns.T)


class ImageStage(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.down = nn.Conv2d(input_channels, output_channels, 5, stride=2, padding=2)
        self.norm = nn.GroupNorm(8, output_channels)
        self.refine = nn.Sequential(
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(8, output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
        )

    def forward(self, value):
        down = F.silu(self.norm(self.down(value)))
        return F.silu(down + self.refine(down) * 0.5)


class TimeResidual(nn.Module):
    def __init__(self, input_channels, output_channels, time_channels):
        super().__init__()
        self.norm_first = nn.GroupNorm(8, input_channels)
        self.first = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.norm_second = nn.GroupNorm(8, output_channels)
        self.time = nn.Linear(time_channels, output_channels * 2)
        self.second = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def forward(self, value, time):
        hidden = self.first(F.silu(self.norm_first(value)))
        scale, shift = self.time(time).chunk(2, dim=1)
        hidden = self.norm_second(hidden)
        hidden = hidden * (1 + scale[:, :, None, None])
        hidden = hidden + shift[:, :, None, None]
        return self.skip(value) + self.second(F.silu(hidden)) * 0.5


class CrossImageAttention(nn.Module):
    def __init__(self, channels, image_channels, heads=4):
        super().__init__()
        self.heads = heads
        self.head_width = channels // heads
        self.query_norm = nn.LayerNorm(channels)
        self.image_norm = nn.LayerNorm(image_channels + 2)
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(image_channels + 2, channels)
        self.value = nn.Linear(image_channels + 2, channels)
        self.mix = nn.Linear(channels, channels)
        self.output_norm = nn.LayerNorm(channels)
        self.feedforward = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, field, image):
        batch, channels, height, width = field.shape
        positions = material_grid(
            *image.shape[-2:], device=image.device, dtype=image.dtype
        )
        positioned = torch.cat((image, positions.expand(batch, -1, -1, -1)), dim=1)
        queries = field.flatten(2).transpose(1, 2)
        keys = self.image_norm(positioned.flatten(2).transpose(1, 2))

        def split_heads(value):
            return value.reshape(batch, -1, self.heads, self.head_width).transpose(1, 2)

        query = split_heads(self.query(self.query_norm(queries)))
        key = split_heads(self.key(keys))
        value = split_heads(self.value(keys))
        scores = torch.matmul(query, key.transpose(-1, -2))
        probabilities = (scores / math.sqrt(self.head_width)).softmax(dim=-1)
        attended = torch.matmul(probabilities, value)
        attended = attended.transpose(1, 2).reshape(batch, -1, channels)
        queries = queries + self.mix(attended)
        queries = queries + self.feedforward(self.output_norm(queries))
        return queries.transpose(1, 2).reshape(batch, channels, height, width)


class CoordinateDenoiser(nn.Module):
    def __init__(self, config=CoordinateDiffusionConfig()):
        super().__init__()
        self.config = config
        width = config.width
        image_channels = [width, width * 2, width * 3, width * 4]
        self.image_stages = nn.ModuleList()
        previous_channels = 5

        for channels in image_channels:
            self.image_stages.append(ImageStage(previous_channels, channels))
            previous_channels = channels

        self.mask_head = nn.Conv2d(width * 3, 1, 1)
        self.aspect_head = nn.Sequential(
            nn.Linear(width * 4, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, 1),
        )
        self.register_buffer("base_grid", material_grid(*config.grid_hw))
        image_positions = material_grid(config.image_edge, config.image_edge)
        self.register_buffer("image_positions", image_positions)
        time_channels = width * 4
        exponents = -math.log(10000) * torch.arange(time_channels // 2)
        frequencies = torch.exp(exponents / (time_channels // 2))
        self.register_buffer("time_frequencies", frequencies)
        self.time_embedding = nn.Sequential(
            nn.Linear(time_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        state_channels = [width * 2, width * 3, width * 4, width * 6]
        input_channels = width * 3 + 10
        self.state_input = nn.Conv2d(input_channels, state_channels[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self.blocks.append(
            TimeResidual(state_channels[0], state_channels[0], time_channels)
        )
        sizes = [config.grid_hw]

        for first, second in zip(state_channels[:-1], state_channels[1:], strict=True):
            self.down.append(nn.Conv2d(first, second, 3, stride=2, padding=1))
            self.blocks.append(TimeResidual(second, second, time_channels))
            sizes.append(tuple((value + 1) // 2 for value in sizes[-1]))

        self.attention = CrossImageAttention(state_channels[2], width * 4)
        self.resize = nn.ModuleList()
        self.up = nn.ModuleList()

        for index in range(3, 0, -1):
            self.resize.append(FixedLinearResize(sizes[index], sizes[index - 1]))
            self.up.append(
                TimeResidual(
                    state_channels[index] + state_channels[index - 1],
                    state_channels[index - 1],
                    time_channels,
                )
            )

        self.endpoint_head = nn.Conv2d(state_channels[0], 2, 3, padding=1)
        nn.init.normal_(self.endpoint_head.weight, std=0.001)
        nn.init.zeros_(self.endpoint_head.bias)

    def configuration(self):
        return asdict(self.config)

    def encode(self, image):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or image.shape[-2:] != (self.config.image_edge, self.config.image_edge)
        ):
            raise ValueError("The configured square RGB analysis frame is required")

        batch = image.shape[0]
        value = torch.cat(
            (image, self.image_positions.expand(batch, -1, -1, -1)), dim=1
        )
        local = None

        for index, stage in enumerate(self.image_stages):
            value = stage(value)

            if index == 2:
                local = value

        return {
            "image": image,
            "local": local,
            "global": value,
            "mask_logits": self.mask_head(local),
            "log_aspect": self.aspect_head(value.mean(dim=(-2, -1)))[:, 0],
        }

    def forward_state(self, encoding, noisy_grid, timesteps, proposal):
        batch = encoding["image"].shape[0]
        expected = (batch, 2, *self.config.grid_hw)

        if (
            noisy_grid.shape != expected
            or proposal.shape != expected
            or timesteps.shape != (batch,)
        ):
            raise ValueError(
                "A complete state, proposal and timestep per photograph are required"
            )

        # The proposal sets sampling sites; image features remain trainable.
        proposal = proposal.detach()
        local = bilinear_feature_sample(encoding["local"], proposal)
        rgb = bilinear_feature_sample(encoding["image"], proposal)
        support = (proposal.abs() <= 1).all(dim=1, keepdim=True)
        support = support.to(local.dtype)
        positions = self.base_grid.expand(batch, -1, -1, -1)
        state = torch.cat((noisy_grid, proposal, positions, local, rgb, support), dim=1)
        phase = timesteps.to(state.dtype)[:, None]
        phase = phase * self.time_frequencies[None]
        time = self.time_embedding(torch.cat((phase.sin(), phase.cos()), dim=1))
        value = self.blocks[0](self.state_input(state), time)
        saved = [value]

        for index, (down, block) in enumerate(
            zip(self.down, self.blocks[1:], strict=True)
        ):
            value = block(down(value), time)

            if index == 1:
                value = self.attention(value, encoding["global"])

            saved.append(value)

        for index, (resize, block) in enumerate(zip(self.resize, self.up, strict=True)):
            value = resize(value)
            value = block(torch.cat((value, saved[-index - 2]), dim=1), time)

        return {
            "grid": positions + self.endpoint_head(value),
            "log_aspect": encoding["log_aspect"],
            "mask_logits": encoding["mask_logits"],
        }

    def forward(self, image, noisy_grid, timesteps, proposal):
        return self.forward_state(self.encode(image), noisy_grid, timesteps, proposal)


class CosineCoordinateSchedule(nn.Module):
    def __init__(self, steps=1000):
        super().__init__()

        if type(steps) is not int or steps < 2:
            raise ValueError("At least two diffusion training timesteps are required")

        times = torch.arange(steps + 1, dtype=torch.float64) / steps
        accumulated = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
        accumulated = accumulated / accumulated[0]
        betas = (1 - accumulated[1:] / accumulated[:-1]).clamp(1e-8, 0.999)
        self.register_buffer("alpha_bar", (1 - betas).cumprod(dim=0).float())

    def add_noise(self, clean, timesteps, noise):
        if clean.shape != noise.shape or timesteps.shape != (clean.shape[0],):
            raise ValueError(
                "Matching clean maps, noise and batched times are required"
            )

        alpha = self.alpha_bar[timesteps][:, None, None, None]
        return alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

    def reverse_step(self, state, endpoint, timestep, previous_timestep):
        if (
            type(timestep) is not int
            or type(previous_timestep) is not int
            or not -1 <= previous_timestep < timestep < len(self.alpha_bar)
        ):
            raise ValueError("Reverse sampling requires strictly decreasing timesteps")

        alpha = self.alpha_bar[timestep]
        previous = (
            self.alpha_bar[previous_timestep]
            if previous_timestep >= 0
            else alpha.new_tensor(1)
        )
        noise = (state - alpha.sqrt() * endpoint) / (1 - alpha).sqrt()
        return previous.sqrt() * endpoint + (1 - previous).sqrt() * noise


@torch.no_grad()
def sample_coordinate_model(
    model, image, *, steps=32, seed=0, kind="diffusion", trace=False
):
    """Run deterministic DDIM updates or the matched direct recurrent control."""
    count = model.config.diffusion_steps

    if (
        type(steps) is not int
        or not 1 <= steps <= count
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or kind not in {"diffusion", "direct"}
    ):
        raise ValueError(
            "Valid sampling steps, integer seed and model kind are required"
        )

    encoding = model.encode(image)
    proposal = material_grid(
        *model.config.grid_hw, device=image.device, dtype=image.dtype
    )
    proposal = proposal.expand(image.shape[0], -1, -1, -1).clone()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = torch.randn(proposal.shape, generator=generator, dtype=image.dtype).to(
        image.device
    )
    schedule = CosineCoordinateSchedule(count).to(
        device=image.device, dtype=image.dtype
    )
    times = torch.linspace(count - 1, 0, steps).round().long().tolist()
    history = []
    result = None

    for index, timestep in enumerate(times):
        time = torch.full(
            (image.shape[0],),
            timestep if kind == "diffusion" else 0,
            device=image.device,
            dtype=torch.long,
        )
        model_state = state if kind == "diffusion" else proposal
        result = model.forward_state(encoding, model_state, time, proposal)
        endpoint = result["grid"]
        previous = times[index + 1] if index + 1 < len(times) else -1

        if trace:
            history.append(
                {
                    "timestep": timestep if kind == "diffusion" else 0,
                    "state_rms": float(state.square().mean().sqrt()),
                    "endpoint_rms": float(endpoint.square().mean().sqrt()),
                    "endpoint_change_rms": float(
                        (endpoint - proposal).square().mean().sqrt()
                    ),
                }
            )

        if kind == "diffusion":
            state = schedule.reverse_step(state, endpoint, timestep, previous)
        else:
            state = endpoint

        proposal = endpoint

    result["sampling_trace"] = history
    result["sampling_seed"] = seed
    result["sampling_kind"] = kind
    return result
