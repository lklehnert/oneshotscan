"""Learn horizontal structure and integrate its directions into a coordinate warp."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
from oneshotscan.geometry.rectified_residual import (
    RectifiedResidualMap,
    material_lattice,
)


@dataclass(frozen=True)
class LineFieldConfig:
    input_size: int = 512
    grid_rows: int = 177
    grid_cols: int = 121
    base_channels: int = 24
    maximum_slope: float = 1.5
    maximum_displacement: float = 0.12
    integration_ridge: float = 0.00001
    vertical_smoothing: float = 0.1

    def __post_init__(self):
        dimensions = (
            self.input_size,
            self.grid_rows,
            self.grid_cols,
            self.base_channels,
        )
        coefficients = (
            self.maximum_slope,
            self.maximum_displacement,
            self.integration_ridge,
            self.vertical_smoothing,
        )

        if (
            any(type(value) is not int for value in dimensions)
            or self.input_size % 32
            or not 128 <= self.input_size <= 1024
            or not 3 <= self.grid_rows <= 257
            or not 3 <= self.grid_cols <= 257
            or self.base_channels not in {16, 24, 32, 48}
            or any(type(value) not in {int, float} for value in coefficients)
            or not all(math.isfinite(value) for value in coefficients)
            or not 0 < self.maximum_slope <= 4
            or not 0 < self.maximum_displacement <= 0.5
            or not 0 < self.integration_ridge <= 1
            or not 0 <= self.vertical_smoothing <= 10
        ):
            raise ValueError("Invalid line-field configuration")

    @property
    def grid_hw(self):
        return self.grid_rows, self.grid_cols


def cosine_basis(size):
    position = torch.arange(size, dtype=torch.float64) + 0.5
    frequency = torch.arange(size, dtype=torch.float64)[:, None]
    basis = torch.cos(math.pi * frequency * position / size)
    basis *= math.sqrt(2 / size)
    basis[0] /= math.sqrt(2)
    return basis.float()


class DirectionIntegrator(nn.Module):
    """Solve a screened Poisson problem with Neumann boundary conditions.

    The unknown is a vertical displacement in the coarse rectified frame. Its
    horizontal differences follow the detected directions, while a small ridge
    and vertical smoothness retain the coarse model's spacing. A cosine basis
    diagonalizes the constant-coefficient system without iterative convergence
    tolerances or a learned reconstruction stage.
    """

    def __init__(self, height, width, ridge, vertical_smoothing):
        super().__init__()
        self.height = height
        self.width = width
        self.ridge = ridge
        self.vertical_smoothing = vertical_smoothing
        self.register_buffer("row_basis", cosine_basis(height))
        self.register_buffer("column_basis", cosine_basis(width))
        row_frequency = torch.arange(height, dtype=torch.float64)
        column_frequency = torch.arange(width, dtype=torch.float64)
        row_eigenvalue = 2 - 2 * torch.cos(math.pi * row_frequency / height)
        column_eigenvalue = 2 - 2 * torch.cos(math.pi * column_frequency / width)
        eigenvalues = (
            ridge
            + vertical_smoothing * row_eigenvalue[:, None]
            + column_eigenvalue[None, :]
        )
        self.register_buffer("eigenvalues", eigenvalues.float())

    def forward(self, slope, confidence):
        if (
            slope.ndim != 4
            or slope.shape[1:] != (1, self.height, self.width)
            or confidence.shape != slope.shape
        ):
            raise ValueError("Direction integration requires matching B1HW fields")

        # Confidence reduces unsupported directions toward the coarse zero slope.
        direction = slope * (0.1 + 0.9 * confidence)
        edges = 0.5 * (direction[..., 1:] + direction[..., :-1])
        edges = edges / (self.width - 1)
        right_hand_side = F.pad(edges, (1, 0)) - F.pad(edges, (0, 1))
        coefficients = self.row_basis @ right_hand_side[:, 0] @ self.column_basis.T
        coefficients = coefficients / self.eigenvalues
        displacement = self.row_basis.T @ coefficients @ self.column_basis
        return displacement[:, None]


def monotone_vertical_warp(displacement, maximum_displacement):
    """Keep the complete paper domain and positive vertical cell heights."""
    height, width = displacement.shape[-2:]
    material = material_lattice(height, width).to(displacement)
    vertical = material[:, 1:2]
    envelope = 4 * vertical * (1 - vertical)
    bounded = maximum_displacement * torch.tanh(displacement / maximum_displacement)
    proposed = vertical + envelope * bounded
    increments = proposed[..., 1:, :] - proposed[..., :-1, :]
    increments = increments.clamp_min(0.05 / (height - 1))
    cumulative = F.pad(increments.cumsum(dim=-2), (0, 0, 1, 0))
    vertical = cumulative / cumulative[..., -1:, :]
    horizontal = material[:, :1].expand(displacement.shape[0], -1, -1, -1)
    return torch.cat((horizontal, vertical), dim=1)


def horizontal_structure_evidence(rgb):
    """Find narrow horizontal ink bands in training-only rectified RGB."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError("Horizontal structure targets require B3HW RGB")

    gray = rgb.mean(dim=1, keepdim=True)
    background = F.avg_pool2d(F.pad(gray, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
    ink = ((background - gray).relu() * 8).clamp(0, 1)
    density = F.avg_pool2d(
        F.pad(ink, (15, 15, 1, 1), mode="replicate"), (3, 31), stride=1
    )
    surrounding = F.avg_pool2d(
        F.pad(density, (0, 0, 7, 7), mode="replicate"), (15, 1), stride=1
    )
    return ((density - surrounding).relu() / 0.08).clamp(0, 1)


class LineFieldMap(RectifiedResidualMap):
    """Predict horizontal tangents and evidence, then integrate a vertical warp.

    The frozen coarse model supplies overall proportions and horizontal layout.
    This experiment specifically tests horizontal-structure straightening; it
    cannot independently correct errors in the coarse horizontal coordinate.
    The network produces no RGB output.
    """

    def __init__(self, coarse, config=LineFieldConfig()):
        super().__init__(coarse, config)
        self.field = nn.Conv2d(config.base_channels, 2, 3, padding=1)
        nn.init.zeros_(self.field.weight)
        nn.init.zeros_(self.field.bias)
        self.integrator = DirectionIntegrator(
            *config.grid_hw,
            config.integration_ridge,
            config.vertical_smoothing,
        )

    def describe_mapping(self):
        return {
            "architecture": "horizontal-structure field and Poisson integration",
            "coarse_model": self.coarse.describe_mapping(),
            "coarse_model_frozen": True,
            "refinement_input": "coarse-rectified RGB, support and geometry",
            "learned_outputs": "horizontal tangent slope and structure evidence",
            "classical_integration": "screened Poisson in a cosine basis",
            "horizontal_coordinate": "preserved from the coarse paper frame",
            "paper_domain": "complete unit square; positive vertical increments",
            "learned_rgb_output": False,
            "line_targets": "training-only geometry and rectified RGB ink bands",
        }

    def predict_line_fields(self, rgb, mask):
        condition, base_field = self.coarse_condition(rgb, mask)
        features = self.stem(condition)
        skips = [features]

        for downsample in self.downsample:
            features = downsample(features)
            skips.append(features)

        features = self.context(features)

        for decode, skip in zip(self.decode, reversed(skips[:-1])):
            features = decode(features, skip)

        from oneshotscan.geometry.latent_query import sample_latent_field

        query_coordinates = material_lattice(*self.config.grid_hw).to(features)
        query_coordinates = query_coordinates.flatten(2).transpose(1, 2)
        query_coordinates = query_coordinates.expand(rgb.shape[0], -1, -1)
        logits = sample_latent_field(self.field(features), query_coordinates)
        logits = logits.transpose(1, 2).reshape(rgb.shape[0], 2, *self.config.grid_hw)
        slope = self.config.maximum_slope * torch.tanh(logits[:, :1])
        confidence = torch.sigmoid(logits[:, 1:2])
        return slope, confidence, condition, base_field

    def training_predictions_with_lines(self, rgb, mask):
        slope, confidence, condition, base_field = self.predict_line_fields(rgb, mask)
        field = self.field_from_lines(slope, confidence, base_field)
        return [field], (slope, confidence, condition)

    def field_from_lines(self, slope, confidence, base_field):
        """Apply the same geometric integration to supplied direction evidence."""
        from oneshotscan.geometry.latent_query import sample_latent_field

        displacement = self.integrator(slope, confidence)
        warp = monotone_vertical_warp(displacement, self.config.maximum_displacement)
        locations = warp.flatten(2).transpose(1, 2)
        field = sample_latent_field(base_field, locations)
        return field.transpose(1, 2).reshape(
            base_field.shape[0], 5, *self.config.grid_hw
        )

    def training_predictions(self, rgb, mask):
        return self.training_predictions_with_lines(rgb, mask)[0]

    @torch.no_grad()
    def line_supervision(self, batch, condition):
        from oneshotscan.geometry.map_training import coordinate_targets

        target_xy, _, _ = coordinate_targets(batch, self.config.grid_hw)
        source_grid = condition[:, 4:6]
        source_grid = F.interpolate(
            source_grid,
            size=self.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )
        source_grid = source_grid.permute(0, 2, 3, 1) * 2 - 1
        true_uv = F.grid_sample(batch["material_uv"], source_grid, align_corners=True)
        support = F.grid_sample(
            batch["label_support"].float(),
            source_grid,
            align_corners=True,
        )
        paper_v = true_uv[:, 1:2]
        dy = (paper_v[..., 2:, :] - paper_v[..., :-2, :]) * (
            0.5 * (self.config.grid_rows - 1)
        )
        dx = (paper_v[..., 2:] - paper_v[..., :-2]) * (
            0.5 * (self.config.grid_cols - 1)
        )
        dy = F.pad(dy, (0, 0, 1, 1), mode="replicate")
        dx = F.pad(dx, (1, 1, 0, 0), mode="replicate")
        slope = -dx / dy.clamp_min(0.1)
        valid = (
            (support > 0.999) & (dy > 0.1) & (slope.abs() <= self.config.maximum_slope)
        )
        valid = -F.max_pool2d(-valid.float(), 3, stride=1, padding=1)
        flat_grid = F.interpolate(
            target_xy, size=(256, 256), mode="bilinear", align_corners=True
        )
        flat_rgb = F.grid_sample(
            batch["image"],
            flat_grid.permute(0, 2, 3, 1) * 2 - 1,
            align_corners=True,
        )
        evidence = horizontal_structure_evidence(flat_rgb)
        evidence = F.grid_sample(
            evidence,
            true_uv.permute(0, 2, 3, 1) * 2 - 1,
            align_corners=True,
        )
        return (
            slope.clamp(-self.config.maximum_slope, self.config.maximum_slope),
            evidence * valid,
            valid,
        )

    def line_loss(self, batch, line_fields):
        slope, confidence, condition = line_fields
        target_slope, target_evidence, valid = self.line_supervision(batch, condition)
        weights = valid * (0.1 + target_evidence)
        direction = ((slope - target_slope).abs() * weights).sum()
        direction = direction / weights.sum().clamp_min(1)
        evidence_loss = F.binary_cross_entropy(
            confidence, target_evidence, reduction="none"
        )
        evidence_loss = (evidence_loss * (1 + 4 * target_evidence)).mean()
        total = 20 * direction + 0.2 * evidence_loss
        return total, {
            "line_direction": direction.detach(),
            "line_evidence": evidence_loss.detach(),
            "line_supervision_coverage": valid.mean(),
        }


def save_line_field_checkpoint(path, model, metadata):
    torch.save(
        {
            "format": "oneshotscan-line-field-map-v1",
            "config": asdict(model.config),
            "coarse_config": asdict(model.coarse.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        Path(path),
    )


def load_line_field_payload(payload):
    if payload.get("format") != "oneshotscan-line-field-map-v1":
        raise ValueError("Unsupported line-field checkpoint")

    coarse = DenseBackwardUNet(DenseMapConfig(**payload["coarse_config"]))
    model = LineFieldMap(coarse, LineFieldConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload.get("metadata", {})
