"""Refine geometry from RGB resampled into the coarse model's paper frame."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseMapConfig,
    MapBlock,
    MapDecoder,
)
from oneshotscan.geometry.latent_query import sample_latent_field


@dataclass(frozen=True)
class RectifiedResidualConfig:
    input_size: int = 512
    grid_rows: int = 177
    grid_cols: int = 121
    base_channels: int = 24
    maximum_displacement: float = 0.12

    def __post_init__(self):
        dimensions = (
            self.input_size,
            self.grid_rows,
            self.grid_cols,
            self.base_channels,
        )

        if (
            any(type(value) is not int for value in dimensions)
            or self.input_size % 32
            or not 128 <= self.input_size <= 1024
            or not 3 <= self.grid_rows <= 257
            or not 3 <= self.grid_cols <= 257
            or self.base_channels not in {16, 24, 32, 48}
            or type(self.maximum_displacement) not in {float, int}
            or not math.isfinite(self.maximum_displacement)
            or not 0 < self.maximum_displacement <= 0.5
        ):
            raise ValueError("Invalid rectified-RGB residual configuration")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


def material_lattice(height, width):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, height),
        torch.linspace(0, 1, width),
        indexing="ij",
    )
    return torch.stack((column, row))[None]


class RectifiedResidualMap(nn.Module):
    """Predict source-coordinate residuals from nearly rectified RGB pixels.

    The coarse network stays frozen. The refinement encoder receives warped
    RGB, warped foreground support, coarse coordinates, relative shape and local
    map derivatives. Its output is a coordinate field. The geometric renderer
    resamples the original photograph after inference.
    """

    # RGB + support + XY + XYZ + horizontal XY + vertical XY.
    condition_channels = 3 + 1 + 2 + 3 + 2 + 2

    def __init__(self, coarse, config=RectifiedResidualConfig()):
        super().__init__()

        if type(coarse) is not DenseBackwardUNet:
            raise ValueError("The residual baseline must be a backward spatial U-Net")

        self.config = config
        self.coarse = coarse.eval().requires_grad_(False)
        channels = tuple(config.base_channels * factor for factor in (1, 2, 4, 6, 8))
        self.stem = nn.Sequential(
            nn.PixelUnshuffle(2), MapBlock(self.condition_channels * 4, channels[0])
        )
        self.downsample = nn.ModuleList(
            MapBlock(first, second, stride=2)
            for first, second in zip(channels[:-1], channels[1:])
        )
        self.context = nn.Sequential(
            MapBlock(channels[-1], channels[-1], dilation=2),
            MapBlock(channels[-1], channels[-1], dilation=4),
        )
        self.decode = nn.ModuleList(
            MapDecoder(first, second)
            for first, second in zip(channels[:0:-1], channels[-2::-1])
        )
        self.field = nn.Conv2d(channels[0], 5, 3, padding=1)
        nn.init.zeros_(self.field.weight)
        nn.init.zeros_(self.field.bias)
        self.register_buffer("material", material_lattice(*config.grid_hw))

    def train(self, mode=True):
        super().train(mode)
        self.coarse.eval()
        return self

    def describe_mapping(self):
        return {
            "architecture": "rectified-RGB source-coordinate residual U-Net",
            "coarse_model": self.coarse.describe_mapping(),
            "coarse_model_frozen": True,
            "rgb_encoder_evaluations": 2,
            "refinement_input": "rectified RGB, support, map, shape and derivatives",
            "refinement_iterations": 1,
            "coordinate_query_model_used": False,
            "global_image_vector_used": False,
            "spatial_skip_connections_used": True,
            "learned_rgb_output": False,
        }

    @torch.no_grad()
    def coarse_condition(self, rgb, mask):
        expected = (3, self.config.input_size, self.config.input_size)

        if (
            rgb.ndim != 4
            or tuple(rgb.shape[1:]) != expected
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
        ):
            raise ValueError(
                "Residual refinement requires configured RGB and B1HW mask"
            )

        coarse_size = (self.coarse.config.input_size,) * 2
        coarse_rgb = F.interpolate(
            rgb * mask, size=coarse_size, mode="bilinear", align_corners=True
        )
        coarse_mask = F.interpolate(mask.float(), size=coarse_size, mode="nearest")
        coarse_xy, coarse_shape = self.coarse(coarse_rgb, coarse_mask)
        coarse_field = torch.cat((coarse_xy, coarse_shape), dim=1)
        work_size = rgb.shape[-2:]
        work_field = F.interpolate(
            coarse_field, size=work_size, mode="bilinear", align_corners=True
        )
        sampling_grid = 2 * work_field[:, :2].permute(0, 2, 3, 1) - 1
        source = torch.cat((rgb * mask, mask.float()), dim=1)
        rectified = F.grid_sample(
            source,
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        horizontal = work_field[:, :2, :, 1:] - work_field[:, :2, :, :-1]
        vertical = work_field[:, :2, 1:, :] - work_field[:, :2, :-1, :]
        horizontal = F.pad(horizontal, (0, 1, 0, 0), mode="replicate")
        vertical = F.pad(vertical, (0, 0, 0, 1), mode="replicate")
        derivatives = torch.cat(
            (
                horizontal * (work_size[1] - 1),
                vertical * (work_size[0] - 1),
            ),
            dim=1,
        )
        derivatives = derivatives.clamp(-4, 4) / 4
        condition = torch.cat((rectified, work_field, derivatives), dim=1)

        if condition.shape[1] != self.condition_channels:
            raise RuntimeError("Residual conditioning channel count is inconsistent")

        base_field = F.interpolate(
            coarse_field, size=self.config.grid_hw, mode="bilinear", align_corners=True
        )
        return condition, base_field

    def training_predictions(self, rgb, mask):
        condition, base_field = self.coarse_condition(rgb, mask)
        features = self.stem(condition)
        skips = [features]

        for downsample in self.downsample:
            features = downsample(features)
            skips.append(features)

        features = self.context(features)

        for decode, skip in zip(self.decode, reversed(skips[:-1])):
            features = decode(features, skip)

        locations = self.material.flatten(2).transpose(1, 2)
        locations = locations.expand(rgb.shape[0], -1, -1)
        residual = sample_latent_field(self.field(features), locations)
        residual = residual.transpose(1, 2).reshape(
            rgb.shape[0], 5, *self.config.grid_hw
        )
        residual = torch.tanh(residual)
        xy = base_field[:, :2] + self.config.maximum_displacement * residual[:, :2]
        shape = base_field[:, 2:] + 0.1 * residual[:, 2:]
        return [torch.cat((xy, shape), dim=1)]

    def forward(self, rgb, mask):
        field = self.training_predictions(rgb, mask)[-1]
        return field[:, :2], field[:, 2:]


def save_rectified_residual_checkpoint(path, model, metadata):
    torch.save(
        {
            "format": "oneshotscan-rectified-rgb-residual-v1",
            "config": asdict(model.config),
            "coarse_config": asdict(model.coarse.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        Path(path),
    )


def load_rectified_residual_payload(payload):
    if payload.get("format") != "oneshotscan-rectified-rgb-residual-v1":
        raise ValueError("Unsupported rectified-RGB residual checkpoint")

    coarse = DenseBackwardUNet(DenseMapConfig(**payload["coarse_config"]))
    model = RectifiedResidualMap(coarse, RectifiedResidualConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload.get("metadata", {})
