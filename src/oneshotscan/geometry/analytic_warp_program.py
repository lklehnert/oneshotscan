"""A finite grammar of composed two-dimensional analytic warp operations."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.function_transport import (
    DeterministicAreaPool2d,
    material_grid,
)


@dataclass(frozen=True)
class WarpProgramConfig:
    hinge_count: int = 8
    bump_count: int = 16

    @property
    def parameter_count(self):
        return 8 + 6 * self.hinge_count + 7 * self.bump_count


def initial_program(config, batch_size, *, device=None, dtype=torch.float32):
    if min(config.hinge_count, config.bump_count) < 0 or batch_size < 1:
        raise ValueError("Program sizes must be nonnegative and batch size positive")

    parameters = torch.zeros(
        batch_size, config.parameter_count, device=device, dtype=dtype
    )
    parameters[:, 0] = 1
    parameters[:, 4] = 1
    offset = 8

    for index in range(config.hinge_count):
        parameters[:, offset] = math.pi * index / max(config.hinge_count, 1)
        parameters[:, offset + 1] = -0.7 + 1.4 * (index + 0.5) / config.hinge_count
        parameters[:, offset + 2] = 0.5
        offset += 6

    side = max(1, math.ceil(math.sqrt(config.bump_count)))

    for index in range(config.bump_count):
        parameters[:, offset] = -0.8 + 1.6 * (index % side) / max(side - 1, 1)
        parameters[:, offset + 1] = -0.8 + 1.6 * (index // side) / max(side - 1, 1)
        parameters[:, offset + 2 : offset + 4] = -0.5
        offset += 7

    return parameters


def execute_program(parameters, config, material_xy):
    """Execute the operator sequence without a free residual sampling grid."""
    if parameters.ndim != 2 or parameters.shape[1] != config.parameter_count:
        raise ValueError("Program parameter count does not match the grammar")

    if material_xy.ndim != 4 or material_xy.shape[1] != 2:
        raise ValueError("Material points require B,2,H,W tensors")

    batch = len(parameters)
    xy = material_xy.expand(batch, -1, -1, -1)
    affine = parameters[:, :6].reshape(batch, 2, 3)
    homogeneous = torch.cat((xy, torch.ones_like(xy[:, :1])), dim=1)
    numerator = torch.einsum("bij,bjhw->bihw", affine, homogeneous)
    denominator = 1 + 0.3 * (torch.tanh(parameters[:, 6:8])[:, :, None, None] * xy).sum(
        1, keepdim=True
    )
    xy = numerator / denominator
    offset = 8

    for _ in range(config.hinge_count):
        operation = parameters[:, offset : offset + 6]
        angle = operation[:, 0, None, None]
        normal = torch.stack((angle.cos(), angle.sin()), dim=1)
        distance = (xy * normal).sum(1) - operation[:, 1, None, None]
        sharpness = 2 + 60 * torch.sigmoid(operation[:, 2, None, None])
        smooth = F.softplus(sharpness * distance) / sharpness
        sharp = distance.clamp_min(0)
        mixture = torch.sigmoid(operation[:, 5, None, None])
        activation = mixture * sharp + (1 - mixture) * smooth
        displacement = 0.3 * torch.tanh(operation[:, 3:5])
        xy = xy + displacement[:, :, None, None] * activation[:, None]
        offset += 6

    for _ in range(config.bump_count):
        operation = parameters[:, offset : offset + 7]
        center = operation[:, :2, None, None]
        scale = 0.04 + 0.8 * torch.sigmoid(operation[:, 2:4, None, None])
        angle = operation[:, 4, None, None]
        relative = xy - center
        dx = angle.cos() * relative[:, 0] + angle.sin() * relative[:, 1]
        dy = -angle.sin() * relative[:, 0] + angle.cos() * relative[:, 1]
        distance = (dx / scale[:, 0]).square() + (dy / scale[:, 1]).square()
        activation = torch.exp(-0.5 * distance)
        displacement = 0.3 * torch.tanh(operation[:, 5:7])
        xy = xy + displacement[:, :, None, None] * activation[:, None]
        offset += 7

    return xy


class AnalyticProgramNet(nn.Module):
    """Predict a fixed-maximum grammar's continuous parameters from RGB only."""

    def __init__(self, config=WarpProgramConfig()):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(48, 96, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(96, 128, 5, stride=2, padding=2),
            nn.GELU(),
            DeterministicAreaPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.GELU(),
        )
        self.program_head = nn.Linear(256, config.parameter_count)
        self.aspect_head = nn.Linear(256, 1)
        self.register_buffer("identity_program", initial_program(config, 1))
        nn.init.normal_(self.program_head.weight, std=1e-4)
        nn.init.zeros_(self.program_head.bias)

    def forward(self, rgb, *, grid_hw=(89, 61)):
        features = self.encoder(rgb)
        parameters = self.identity_program + self.program_head(features)
        points = material_grid(grid_hw, device=rgb.device, dtype=rgb.dtype)
        return {
            "program": parameters,
            "xy": execute_program(parameters, self.config, points),
            "log_aspect": self.aspect_head(features)[:, 0],
        }
