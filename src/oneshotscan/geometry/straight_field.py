"""Learn unoriented straight-content cues and fit a coordinate-only correction."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.rectified_residual import (
    RectifiedResidualConfig,
    RectifiedResidualMap,
    material_lattice,
)
from oneshotscan.geometry.straightening import (
    StraighteningConfig,
    fit_straight_traces,
    invert_forward_grid,
    trace_tangent_field,
)


@dataclass(frozen=True)
class StraightFieldConfig(RectifiedResidualConfig):
    trace_size: int = 128
    maximum_traces: int = 48
    minimum_confidence: float = 0.35
    fitting_size: int = 25

    def __post_init__(self):
        super().__post_init__()

        if (
            type(self.trace_size) is not int
            or not 32 <= self.trace_size <= 256
            or type(self.maximum_traces) is not int
            or not 1 <= self.maximum_traces <= 96
            or type(self.fitting_size) is not int
            or not 5 <= self.fitting_size <= 65
            or not math.isfinite(self.minimum_confidence)
            or not 0 < self.minimum_confidence <= 1
        ):
            raise ValueError("Invalid arbitrary-direction straight-field configuration")


@lru_cache(maxsize=1)
def _oriented_kernels():
    coordinates = torch.arange(-15, 16, dtype=torch.float32)
    vertical, horizontal = torch.meshgrid(coordinates, coordinates, indexing="ij")
    kernels = []
    angles = torch.arange(12, dtype=torch.float32) * (math.pi / 12)

    for angle in angles:
        along = horizontal * angle.cos() + vertical * angle.sin()
        across = -horizontal * angle.sin() + vertical * angle.cos()
        center = ((along.abs() <= 14) & (across.abs() <= 1.5)).float()
        surround = ((along.abs() <= 14) & (across.abs() <= 7.5)).float()
        kernels.append(center / center.sum() - surround / surround.sum())

    return torch.stack(kernels)[:, None], angles


def straight_structure_evidence(rgb):
    """Training-only oriented ink-band proxies, with ambiguous crossings downweighted.

    These labels describe local elongated contrast in the known flat texture.
    They are automatically generated proxies and do not provide semantic proof
    that artwork or a particular glyph belongs to an intrinsically straight line.
    """
    if rgb.ndim != 4 or rgb.shape[1] != 3 or min(rgb.shape[-2:]) < 32:
        raise ValueError(
            "Straight-structure targets require B3HW RGB of at least 32 pixels"
        )

    gray = rgb.mean(dim=1, keepdim=True)
    background = F.avg_pool2d(F.pad(gray, (7, 7, 7, 7), mode="replicate"), 15, stride=1)
    ink = ((background - gray).relu() * 8).clamp(0, 1)
    kernels, angles = _oriented_kernels()
    responses = F.conv2d(F.pad(ink, (15, 15, 15, 15)), kernels.to(rgb))
    responses = (responses.relu() / 0.08).clamp(0, 1)
    weights = responses.pow(4)
    angles = angles.to(rgb)[None, :, None, None]
    direction = torch.cat(
        (
            (weights * (2 * angles).cos()).sum(1, keepdim=True),
            (weights * (2 * angles).sin()).sum(1, keepdim=True),
        ),
        dim=1,
    )
    magnitude = torch.linalg.vector_norm(direction, dim=1, keepdim=True)
    coherence = magnitude / weights.sum(1, keepdim=True).clamp_min(1e-6)
    direction = direction / magnitude.clamp_min(1e-6)
    confidence = responses.amax(1, keepdim=True) * coherence.square()
    return torch.cat((direction, confidence), dim=1)


def spatial_derivatives(field):
    horizontal = (field[..., 2:] - field[..., :-2]) * (0.5 * (field.shape[-1] - 1))
    vertical = (field[..., 2:, :] - field[..., :-2, :]) * (0.5 * (field.shape[-2] - 1))
    horizontal = F.pad(horizontal, (1, 1, 0, 0), mode="replicate")
    vertical = F.pad(vertical, (0, 0, 1, 1), mode="replicate")
    return horizontal, vertical


class StraightFieldMap(RectifiedResidualMap):
    """Predict tangent/confidence fields; solve the image warp geometrically.

    Training supervises the detector with geometry-projected flat-texture cues.
    Inference sees the photograph and predicted foreground only. Straightness
    leaves absolute scale and unsupported regions underconstrained, so the
    frozen coarse map and complete perimeter remain anchors for the correction.
    """

    def __init__(self, coarse, config=StraightFieldConfig()):
        super().__init__(coarse, config)
        self.field = nn.Conv2d(config.base_channels, 3, 3, padding=1)
        nn.init.zeros_(self.field.weight)
        nn.init.zeros_(self.field.bias)

        with torch.no_grad():
            self.field.bias[0] = 1

    def predict_structure(self, rgb, mask):
        condition, base_field = self.coarse_condition(rgb, mask)
        features = self.stem(condition)
        skips = [features]

        for downsample in self.downsample:
            features = downsample(features)
            skips.append(features)

        features = self.context(features)

        for decode, skip in zip(self.decode, reversed(skips[:-1])):
            features = decode(features, skip)

        logits = F.interpolate(
            self.field(features),
            size=self.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )
        direction = F.normalize(logits[:, :2], dim=1, eps=1e-6)
        support = F.interpolate(
            condition[:, 3:4],
            size=self.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        ).clamp(0, 1)
        confidence = torch.sigmoid(logits[:, 2:3]) * support
        return direction, confidence, condition, base_field

    def training_predictions_with_lines(self, rgb, mask):
        direction, confidence, condition, base_field = self.predict_structure(rgb, mask)
        # The sparse geometric solve is deliberately outside detector training.
        # Geometry loss records the fixed coarse baseline; cue loss learns the
        # detector. Native validation evaluates the actual fitted correction.
        return [base_field], (direction, confidence, condition)

    def training_predictions(self, rgb, mask):
        return self.training_predictions_with_lines(rgb, mask)[0]

    @torch.no_grad()
    def line_supervision(self, batch, condition):
        from oneshotscan.geometry.map_training import coordinate_targets

        target_xy, _, _ = coordinate_targets(batch, self.config.grid_hw)
        flat_xy = F.interpolate(
            target_xy, size=(256, 256), mode="bilinear", align_corners=True
        )
        flat_rgb = F.grid_sample(
            batch["image"],
            flat_xy.permute(0, 2, 3, 1) * 2 - 1,
            align_corners=True,
        )
        flat_structure = straight_structure_evidence(flat_rgb)
        source_xy = F.interpolate(
            condition[:, 4:6],
            size=self.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )
        source_grid = source_xy.permute(0, 2, 3, 1) * 2 - 1
        true_uv = F.grid_sample(batch["material_uv"], source_grid, align_corners=True)
        support = F.grid_sample(
            batch["label_support"].float(), source_grid, align_corners=True
        )
        flat_cues = F.grid_sample(
            flat_structure,
            true_uv.permute(0, 2, 3, 1) * 2 - 1,
            align_corners=True,
        )
        horizontal, vertical = spatial_derivatives(true_uv)
        determinant = horizontal[:, :1] * vertical[:, 1:2]
        determinant -= horizontal[:, 1:2] * vertical[:, :1]
        angle = 0.5 * torch.atan2(flat_cues[:, 1:2], flat_cues[:, :1])
        canonical_x = angle.cos()
        canonical_y = angle.sin()
        tangent_x = vertical[:, 1:2] * canonical_x - vertical[:, :1] * canonical_y
        tangent_y = -horizontal[:, 1:2] * canonical_x + horizontal[:, :1] * canonical_y
        tangent = torch.cat(
            (
                tangent_x * (self.config.grid_cols - 1),
                tangent_y * (self.config.grid_rows - 1),
            ),
            dim=1,
        )
        tangent = F.normalize(tangent, dim=1, eps=1e-6)
        target_direction = torch.cat(
            (
                tangent[:, :1].square() - tangent[:, 1:2].square(),
                2 * tangent[:, :1] * tangent[:, 1:2],
            ),
            dim=1,
        )
        valid = ((support > 0.999) & (determinant > 0.05)).float()
        valid = -F.max_pool2d(-valid, 3, stride=1, padding=1)
        target_confidence = flat_cues[:, 2:3].clamp(0, 1) * valid
        return target_direction, target_confidence, valid

    def line_loss(self, batch, line_fields):
        direction, confidence, condition = line_fields
        target_direction, target_confidence, valid = self.line_supervision(
            batch, condition
        )
        angular_error = 1 - (direction * target_direction).sum(1, keepdim=True).clamp(
            -1, 1
        )
        weight = valid * target_confidence
        direction_loss = (angular_error * weight).sum() / weight.sum().clamp_min(1)
        evidence_loss = F.binary_cross_entropy(
            confidence.clamp(1e-6, 1 - 1e-6),
            target_confidence,
            reduction="none",
        )
        evidence_weight = valid * (1 + 4 * target_confidence)
        evidence_loss = (
            evidence_loss * evidence_weight
        ).sum() / evidence_weight.sum().clamp_min(1)
        total = 5 * direction_loss + evidence_loss
        return total, {
            "line_direction": direction_loss.detach(),
            "line_evidence": evidence_loss.detach(),
            "line_supervision_coverage": valid.mean(),
        }

    @torch.no_grad()
    def forward(self, rgb, mask):
        direction, confidence, condition, base_field = self.predict_structure(rgb, mask)
        field = self.field_from_structure(direction, confidence, condition, base_field)
        return field[:, :2], field[:, 2:]

    @torch.no_grad()
    def field_from_structure(self, direction, confidence, condition, base_field):
        """Fit and compose a warp from supplied straight-content evidence."""
        size = self.config.trace_size
        # Convert pixel-frame tangents to the square tracing raster before
        # interpolating their double-angle representation.
        angle = 0.5 * torch.atan2(direction[:, 1:2], direction[:, :1])
        tangent_x = angle.cos() / (self.config.grid_cols - 1)
        tangent_y = angle.sin() / (self.config.grid_rows - 1)
        angle = torch.atan2(tangent_y, tangent_x)
        square_direction = torch.cat(((2 * angle).cos(), (2 * angle).sin()), dim=1)
        square_direction = F.interpolate(
            square_direction,
            size=(size, size),
            mode="bilinear",
            align_corners=True,
        )
        square_confidence = F.interpolate(
            confidence, size=(size, size), mode="bilinear", align_corners=True
        )
        support = F.interpolate(condition[:, 3:4], size=(size, size), mode="nearest")
        warps = []

        for index in range(base_field.shape[0]):
            traces = trace_tangent_field(
                square_direction[index].cpu().numpy(),
                square_confidence[index, 0].cpu().numpy(),
                support[index, 0].cpu().numpy() > 0.99,
                minimum_confidence=self.config.minimum_confidence,
                maximum_traces=self.config.maximum_traces,
                minimum_length_pixels=0.15 * size,
            )
            forward, diagnostics = fit_straight_traces(
                traces,
                StraighteningConfig(
                    grid_hw=(self.config.fitting_size,) * 2,
                    maximum_displacement=self.config.maximum_displacement,
                ),
            )

            if not diagnostics["solver_converged"]:
                raise RuntimeError(
                    "Straight-content least-squares fit did not converge"
                )

            warps.append(invert_forward_grid(forward, self.config.grid_hw))

        locations = torch.from_numpy(np.stack(warps)).to(base_field)
        locations = locations.flatten(1, 2)
        field = sample_latent_field(base_field, locations)
        return field.transpose(1, 2).reshape(
            base_field.shape[0], 5, *self.config.grid_hw
        )

    def describe_mapping(self):
        return {
            "representation": "arbitrary-direction straight-content field and geometric fit",
            "coarse_model_frozen": True,
            "detector_outputs": "cos(2 theta), sin(2 theta), confidence",
            "direction_constraints": "predicted tangent traces; alternating total least squares",
            "paper_perimeter": "fixed complete coarse page boundary",
            "training_labels": "geometry-projected oriented ink-band proxies",
            "learned_rgb_output": False,
            "absolute_geometry_identified_by_straightness": False,
        }


def save_straight_field_checkpoint(path, model, metadata):
    torch.save(
        {
            "format": "oneshotscan-straight-field-map-v1",
            "config": asdict(model.config),
            "coarse_config": asdict(model.coarse.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_straight_field_payload(payload):
    coarse = DenseBackwardUNet(DenseMapConfig(**payload["coarse_config"]))
    model = StraightFieldMap(coarse, StraightFieldConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), payload.get("metadata", {})
