"""Pullback operators on independent source functions and material hat bases."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


PROBE_COUNT = 14


class DeterministicAreaPool2d(nn.Module):
    """Use explicit bin means so CUDA backward avoids adaptive-pool atomics."""

    def __init__(self, output_hw):
        super().__init__()
        self.output_hw = (
            (output_hw, output_hw) if isinstance(output_hw, int) else tuple(output_hw)
        )

        if len(self.output_hw) != 2 or min(self.output_hw) < 1:
            raise ValueError("Pooling output dimensions must be positive")

    def forward(self, features):
        height, width = features.shape[-2:]
        output_height, output_width = self.output_hw
        rows = []

        for row in range(output_height):
            first_row = row * height // output_height
            last_row = ((row + 1) * height + output_height - 1) // output_height
            columns = []

            for column in range(output_width):
                first_column = column * width // output_width
                last_column = ((column + 1) * width + output_width - 1) // output_width
                patch = features[..., first_row:last_row, first_column:last_column]
                columns.append(patch.mean(dim=(-2, -1)))

            rows.append(torch.stack(columns, dim=-1))

        return torch.stack(rows, dim=-2)


def material_grid(grid_hw, *, device=None, dtype=torch.float32):
    if len(grid_hw) != 2 or min(grid_hw) < 2:
        raise ValueError("A material basis requires at least two nodes per axis")

    v, u = torch.meshgrid(
        torch.linspace(-1, 1, grid_hw[0], device=device, dtype=dtype),
        torch.linspace(-1, 1, grid_hw[1], device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((u, v))[None]


def source_functions(xy):
    if xy.ndim != 4 or xy.shape[1] != 2:
        raise ValueError("Source functions require B,2,H,W coordinate tensors")

    x, y = xy.unbind(1)
    return torch.stack(
        (
            torch.ones_like(x),
            x,
            y,
            x.square(),
            x * y,
            y.square(),
            torch.sin(math.pi * x),
            torch.cos(math.pi * x),
            torch.sin(math.pi * y),
            torch.cos(math.pi * y),
            torch.sin(2 * math.pi * x),
            torch.cos(2 * math.pi * x),
            torch.sin(2 * math.pi * y),
            torch.cos(2 * math.pi * y),
        ),
        dim=1,
    )


def source_function_jacobian(xy):
    x, y = xy.unbind(1)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    dx = torch.stack(
        (
            zero,
            one,
            zero,
            2 * x,
            y,
            zero,
            math.pi * torch.cos(math.pi * x),
            -math.pi * torch.sin(math.pi * x),
            zero,
            zero,
            2 * math.pi * torch.cos(2 * math.pi * x),
            -2 * math.pi * torch.sin(2 * math.pi * x),
            zero,
            zero,
        ),
        dim=1,
    )
    dy = torch.stack(
        (
            zero,
            zero,
            one,
            zero,
            x,
            2 * y,
            zero,
            zero,
            math.pi * torch.cos(math.pi * y),
            -math.pi * torch.sin(math.pi * y),
            zero,
            zero,
            2 * math.pi * torch.cos(2 * math.pi * y),
            -2 * math.pi * torch.sin(2 * math.pi * y),
        ),
        dim=1,
    )
    return dx, dy


def algebra_residuals(values):
    if values.ndim != 4 or values.shape[1] != PROBE_COUNT:
        raise ValueError("A function operator must retain all independent probes")

    x, y = values[:, 1], values[:, 2]
    return torch.stack(
        (
            values[:, 0] - 1,
            values[:, 3] - x.square(),
            values[:, 4] - x * y,
            values[:, 5] - y.square(),
            values[:, 6].square() + values[:, 7].square() - 1,
            values[:, 8].square() + values[:, 9].square() - 1,
            values[:, 10] - 2 * values[:, 6] * values[:, 7],
            values[:, 11] - (values[:, 7].square() - values[:, 6].square()),
            values[:, 12] - 2 * values[:, 8] * values[:, 9],
            values[:, 13] - (values[:, 9].square() - values[:, 8].square()),
        ),
        dim=1,
    )


def recover_coordinates(values, *, iterations=8):
    """Project independently predicted function values onto the source manifold."""
    if values.ndim != 4 or values.shape[1] != PROBE_COUNT:
        raise ValueError("Coordinate recovery requires all source-function columns")

    if not torch.isfinite(values).all() or iterations < 1:
        raise ValueError("Function values must be finite and iteration count positive")

    xy = values[:, 1:3].clone()

    for _ in range(iterations):
        residual = source_functions(xy) - values
        dx, dy = source_function_jacobian(xy)
        xx = dx.square().sum(1) + 1e-6
        yy = dy.square().sum(1) + 1e-6
        cross = (dx * dy).sum(1)
        bx, by = (dx * residual).sum(1), (dy * residual).sum(1)
        determinant = (xx * yy - cross.square()).clamp_min(1e-8)
        delta_x = (yy * bx - cross * by) / determinant
        delta_y = (xx * by - cross * bx) / determinant
        delta = torch.stack((delta_x, delta_y), dim=1)
        xy = xy - delta.clamp(-0.2, 0.2)

    return xy


@dataclass(frozen=True)
class FunctionTransportConfig:
    material_hw: tuple[int, int] = (65, 49)
    channels: int = 48
    latent_width: int = 192
    coordinate_control: bool = False


class FunctionTransportNet(nn.Module):
    """RGB-conditioned coefficients of a pullback in a bilinear hat basis."""

    def __init__(self, config=FunctionTransportConfig()):
        super().__init__()

        if min(config.material_hw) < 2 or config.channels < 8:
            raise ValueError("Invalid function-transport network configuration")

        self.config = config
        width = config.channels
        layers = []
        incoming = 3

        for outgoing in (width // 2, width, width * 2, width * 2):
            layers.extend(
                (
                    nn.Conv2d(incoming, outgoing, 5, stride=2, padding=2),
                    nn.GroupNorm(4, outgoing),
                    nn.GELU(),
                    nn.Conv2d(outgoing, outgoing, 3, padding=1),
                    nn.GroupNorm(4, outgoing),
                    nn.GELU(),
                )
            )
            incoming = outgoing

        self.encoder = nn.Sequential(*layers)
        output_channels = 2 if config.coordinate_control else PROBE_COUNT - 1
        self.output_channels = output_channels
        self.head = nn.Sequential(
            DeterministicAreaPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(incoming * 16, config.latent_width),
            nn.GELU(),
            nn.Linear(
                config.latent_width,
                output_channels * math.prod(config.material_hw),
            ),
        )
        identity = material_grid(config.material_hw)
        baseline = (
            identity if config.coordinate_control else source_functions(identity)[:, 1:]
        )
        self.register_buffer("identity_operator", baseline)
        nn.init.normal_(self.head[-1].weight, std=1e-4)
        nn.init.zeros_(self.head[-1].bias)
        self.aspect_head = nn.Sequential(
            DeterministicAreaPool2d(1), nn.Flatten(), nn.Linear(incoming, 1)
        )
        nn.init.zeros_(self.aspect_head[-1].bias)

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("The inference model accepts RGB photographs only")

        features = self.encoder(rgb)
        coefficients = (
            self.head(features).reshape(
                len(rgb), self.output_channels, *self.config.material_hw
            )
            + self.identity_operator
        )
        log_aspect = self.aspect_head(features)[:, 0]

        if self.config.coordinate_control:
            return {"xy": coefficients, "log_aspect": log_aspect}

        constant = torch.ones_like(coefficients[:, :1])
        return {
            "operator": torch.cat((constant, coefficients), dim=1),
            "log_aspect": log_aspect,
        }


def function_transport_loss(prediction, target_xy, target_log_aspect):
    if "operator" in prediction:
        target_functions = source_functions(target_xy)
        fit = F.mse_loss(prediction["operator"], target_functions)
        algebra = algebra_residuals(prediction["operator"]).square().mean()
    else:
        fit = F.mse_loss(prediction["xy"], target_xy)
        algebra = fit.new_zeros(())

    aspect = F.smooth_l1_loss(prediction["log_aspect"], target_log_aspect)
    loss = fit + 0.05 * algebra + 0.1 * aspect
    return loss, {"function_fit": fit, "algebra": algebra, "aspect": aspect}
