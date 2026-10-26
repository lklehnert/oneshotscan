"""Predict relative diffuse spherical harmonics from the original RGB alone."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.compact_grid import GridBlock
from oneshotscan.lighting.spherical_lighting import render_irradiance


SCHEMA = "oneshotscan-original-rgb-sh-v1"


@dataclass(frozen=True)
class RawSHConfig:
    input_size: int = 256
    width: int = 16
    minimum_field: float = 0.005
    maximum_field: float = 1.5

    def __post_init__(self):
        if (
            self.input_size not in (128, 256, 384)
            or type(self.width) is not int
            or not 8 <= self.width <= 32
            or not 0 < self.minimum_field < 0.1
            or not 1 <= self.maximum_field <= 4
        ):
            raise ValueError(
                "Invalid original-RGB SH input size, width or field bounds"
            )


class RawRGBLightingNet(nn.Module):
    """Infer 27 coefficients in the relative material frame; RGB is the sole input.

    Monocular RGB does not identify a unique physical environment map. Normals
    are used to supervise and render irradiance, never as a predictor input.
    """

    SCHEMA = SCHEMA

    def __init__(self, config=RawSHConfig()):
        super().__init__()
        self.config = config
        width = config.width
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1),
            nn.ReLU6(),
            GridBlock(width, 2 * width, stride=2),
            GridBlock(2 * width, 3 * width, stride=2),
            GridBlock(3 * width, 4 * width, stride=2),
            GridBlock(4 * width, 4 * width, dilation=2),
            GridBlock(4 * width, 4 * width, dilation=4),
        )
        self.head = nn.Linear(4 * width, 27)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.head.bias.data.reshape(3, 9)[:, 0] = 1.8

    def forward(self, original_rgb):
        if not torch.jit.is_tracing() and (
            original_rgb.ndim != 4
            or original_rgb.shape[1] != 3
            or min(original_rgb.shape[2:]) < 32
        ):
            raise ValueError("Original-RGB SH prediction requires a B3HW photograph")

        image = F.interpolate(
            original_rgb,
            (self.config.input_size, self.config.input_size),
            mode="bilinear",
            align_corners=False,
        )
        feature = self.encoder(image).mean((2, 3))
        raw = self.head(feature).reshape(-1, 3, 9)
        dc = F.softplus(raw[:, :, :1])
        return torch.cat((dc, 1.5 * torch.tanh(raw[:, :, 1:])), -1)

    def field(self, coefficients, normals):
        return render_irradiance(coefficients, normals).clamp(
            self.config.minimum_field, self.config.maximum_field
        )


def save_raw_sh_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_raw_sh_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected original-RGB-only SH weights; legacy inputs differ")

    model = RawRGBLightingNet(RawSHConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]
