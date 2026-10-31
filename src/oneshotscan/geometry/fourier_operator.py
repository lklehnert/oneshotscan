"""Document geometry from global Fourier-domain integral layers.

Layer construction follows Li et al., Fourier Neural Operator, ICLR 2021.
This RGB-to-geometry task has no PDE, external weights or solver input.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


FOURIER_SCHEMA = "oneshotscan-rgb-fourier-geometry-v1"


@dataclass(frozen=True)
class FourierGeometryConfig:
    input_edge: int = 640
    patch_size: int = 8
    width: int = 64
    modes: int = 20
    layers: int = 6
    padding: int = 8
    grid_hw: tuple[int, int] = (89, 61)

    def __post_init__(self):
        sizes = (
            self.input_edge,
            self.patch_size,
            self.width,
            self.modes,
            self.layers,
            self.padding,
        )

        if (
            any(type(value) is not int for value in sizes)
            or self.input_edge < 32
            or self.patch_size < 1
            or self.input_edge % self.patch_size
            or self.width < 4
            or self.modes < 1
            or not 1 <= self.layers <= 32
            or self.padding < 0
            or not isinstance(self.grid_hw, (tuple, list))
            or len(self.grid_hw) != 2
            or any(type(size) is not int or size < 3 for size in self.grid_hw)
        ):
            raise ValueError("Valid Fourier model dimensions are required")

        token_edge = self.input_edge // self.patch_size + self.padding

        if token_edge < 2 * self.modes or token_edge // 2 + 1 < self.modes:
            raise ValueError(
                "Fourier modes must fit without overlapping frequency bands"
            )

        object.__setattr__(self, "grid_hw", tuple(self.grid_hw))


class FourierIntegral(nn.Module):
    """Mix channels independently at retained positive/negative row frequencies."""

    def __init__(self, width, modes):
        super().__init__()
        self.width = width
        self.modes = modes
        scale = (2 * width) ** -0.5
        self.kernel = nn.Parameter(
            torch.randn(2, width, width, modes, modes, 2) * scale
        )

    def forward(self, field):
        height, width = field.shape[-2:]
        spectrum = torch.fft.rfft2(field, norm="ortho")
        result = spectrum.new_zeros(field.shape[0], self.width, height, width // 2 + 1)
        kernel = torch.view_as_complex(self.kernel.contiguous())
        modes = self.modes
        result[:, :, :modes, :modes] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, :modes, :modes], kernel[0]
        )
        result[:, :, -modes:, :modes] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, -modes:, :modes], kernel[1]
        )
        return torch.fft.irfft2(result, s=(height, width), norm="ortho")


class FourierBlock(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.normalization = nn.LayerNorm(width)
        self.integral = FourierIntegral(width, modes)
        self.local = nn.Linear(width, width)
        self.channel_mix = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, field):
        normalized = self.normalization(field.permute(0, 2, 3, 1))
        global_update = self.integral(normalized.permute(0, 3, 1, 2))
        local_update = self.local(normalized).permute(0, 3, 1, 2)
        mixed = F.gelu(global_update + local_update).permute(0, 2, 3, 1)
        return field + self.channel_mix(mixed).permute(0, 3, 1, 2)


def linear_interpolation_weights(source_size, target_size):
    positions = torch.linspace(0, source_size - 1, target_size)
    lower = positions.floor().to(torch.int64)
    upper = (lower + 1).clamp_max(source_size - 1)
    fraction = positions - lower
    rows = torch.arange(target_size)
    weights = torch.zeros(target_size, source_size)
    weights[rows, lower] = 1 - fraction
    weights[rows, upper] += fraction
    return weights


class FourierGeometry(nn.Module):
    """Predict a complete normalized source grid and its physical log aspect."""

    def __init__(self, config=FourierGeometryConfig()):
        super().__init__()
        self.config = config
        channels = 3 * config.patch_size**2 + 2
        self.lift = nn.Linear(channels, config.width)
        self.blocks = nn.ModuleList(
            FourierBlock(config.width, config.modes) for _ in range(config.layers)
        )
        self.coordinate_head = nn.Sequential(
            nn.LayerNorm(config.width),
            nn.Linear(config.width, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )
        self.aspect_head = nn.Sequential(
            nn.Linear(config.width, 64), nn.GELU(), nn.Linear(64, 1)
        )
        nn.init.normal_(self.coordinate_head[-1].weight, std=0.001)
        nn.init.zeros_(self.coordinate_head[-1].bias)
        nn.init.normal_(self.aspect_head[-1].weight, std=0.001)
        nn.init.constant_(self.aspect_head[-1].bias, -0.35667494393873245)
        v, u = torch.meshgrid(
            torch.linspace(0, 1, config.grid_hw[0]),
            torch.linspace(0, 1, config.grid_hw[1]),
            indexing="ij",
        )
        base = torch.stack((0.12 + 0.76 * u, 0.12 + 0.76 * v), dim=0)
        self.register_buffer("base_grid", base[None])
        token_edge = config.input_edge // config.patch_size
        self.register_buffer(
            "row_interpolation",
            linear_interpolation_weights(token_edge, config.grid_hw[0]),
        )
        self.register_buffer(
            "column_interpolation",
            linear_interpolation_weights(token_edge, config.grid_hw[1]),
        )

    def forward(self, image):
        edge = self.config.input_edge

        if not torch.jit.is_tracing():
            if image.ndim != 4 or image.shape[1:] != (3, edge, edge):
                raise ValueError(
                    "The model requires a BCHW RGB batch at its recorded edge"
                )

        patches = F.pixel_unshuffle(image * 2 - 1, self.config.patch_size)
        height, width = patches.shape[-2:]
        v, u = torch.meshgrid(
            (torch.arange(height, device=image.device, dtype=image.dtype) + 0.5)
            / height,
            (torch.arange(width, device=image.device, dtype=image.dtype) + 0.5) / width,
            indexing="ij",
        )
        coordinates = torch.stack((u, v), dim=-1)[None]
        coordinates = coordinates.expand(image.shape[0], -1, -1, -1)
        features = torch.cat((patches.permute(0, 2, 3, 1), coordinates), dim=-1)
        field = self.lift(features).permute(0, 3, 1, 2)
        field = F.pad(field, (0, self.config.padding, 0, self.config.padding))

        for block in self.blocks:
            field = block(field)

        field = field[:, :, :height, :width]
        log_aspect = self.aspect_head(field.mean(dim=(-2, -1)))[:, 0]
        # Dense separable weights avoid CUDA atomic interpolation gradients.
        output_features = torch.matmul(field, self.column_interpolation.T)
        output_features = torch.matmul(self.row_interpolation, output_features)
        output_features = output_features.permute(0, 2, 3, 1)
        displacement = self.coordinate_head(output_features).permute(0, 3, 1, 2)
        grid = self.base_grid + 0.5 * torch.tanh(displacement)
        return grid, log_aspect


def checkpoint_payload(model, provenance):
    return {
        "schema": FOURIER_SCHEMA,
        "config": asdict(model.config),
        "model": model.state_dict(),
        "provenance": json.loads(json.dumps(provenance)),
    }


def save_fourier_geometry(model, path, provenance):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_payload(model, provenance), temporary)
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_fourier_geometry(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload.get("schema") != FOURIER_SCHEMA:
        raise ValueError("The checkpoint is not an RGB Fourier geometry model")

    config = FourierGeometryConfig(**payload["config"])
    model = FourierGeometry(config)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model, payload["provenance"]
