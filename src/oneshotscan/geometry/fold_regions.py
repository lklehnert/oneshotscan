"""Continuous sampling maps with independently varying slopes at learned creases."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig
from oneshotscan.geometry.paper_attention import evaluate_paper_field


@dataclass(frozen=True)
class FoldRegionConfig(DenseMapConfig):
    grid_rows: int = 177
    grid_cols: int = 121
    crease_count: int = 12
    crease_width: float = 0.015
    hinge_displacement: float = 0.15

    def __post_init__(self):
        super().__post_init__()

        if (
            type(self.crease_count) is not int
            or not 1 <= self.crease_count <= 32
            or type(self.crease_width) not in {int, float}
            or not math.isfinite(self.crease_width)
            or not 0 < self.crease_width <= 0.1
            or type(self.hinge_displacement) not in {int, float}
            or not math.isfinite(self.hinge_displacement)
            or not 0 < self.hinge_displacement <= 0.5
        ):
            raise ValueError("Invalid crease-defined region configuration")


def crease_hinges(material, parameters, width):
    """Evaluate exact continuous hinges and a separate soft detection field.

    Each line divides material space into two regions. ReLU keeps their shared
    position continuous and allows different derivatives on either side. The
    Gaussian field provides fold supervision; it does not soften the hinge.
    Parameters contain angle, signed center offset, and presence logit.
    """
    if (
        material.ndim != 4
        or material.shape[1] != 2
        or parameters.ndim != 3
        or parameters.shape[-1] != 3
        or material.shape[0] not in {1, parameters.shape[0]}
        or not math.isfinite(width)
        or width <= 0
    ):
        raise ValueError("Crease evaluation needs B2HW material and BK3 parameters")

    angle, offset, presence = parameters.unbind(-1)
    normal = torch.stack((angle.cos(), angle.sin()), dim=-1)
    centered = material - 0.5
    distance = torch.einsum("bkc,bchw->bkhw", normal, centered)
    distance = distance - offset[:, :, None, None]
    confidence = presence.sigmoid()[:, :, None, None]
    hinges = F.relu(distance) * confidence
    detection = confidence * torch.exp(-0.5 * (distance / width).square())
    field = 1 - torch.prod(1 - detection, dim=1, keepdim=True)
    return hinges, field


def material_fold_target(shape):
    """Derive material-domain normal-change labels from training geometry.

    Degenerate tangents have no fold label. These labels are used only in the
    training loss; the model receives ordinary foreground RGB and its mask.
    """
    if shape.ndim != 4 or shape.shape[1] != 3 or min(shape.shape[-2:]) < 3:
        raise ValueError("Fold supervision requires B3HW surface coordinates")

    tangent_x = shape[..., :, 2:] - shape[..., :, :-2]
    tangent_y = shape[..., 2:, :] - shape[..., :-2, :]
    tangent_x = F.pad(tangent_x, (1, 1, 0, 0), mode="replicate")
    tangent_y = F.pad(tangent_y, (0, 0, 1, 1), mode="replicate")
    normal = torch.cross(tangent_x, tangent_y, dim=1)
    valid = normal.square().sum(1, keepdim=True) > 1e-16
    normal = F.normalize(normal, dim=1, eps=1e-8)
    horizontal = (normal[..., 1:] * normal[..., :-1]).sum(1, keepdim=True)
    vertical = (normal[..., 1:, :] * normal[..., :-1, :]).sum(1, keepdim=True)
    horizontal_valid = valid[..., 1:] & valid[..., :-1]
    vertical_valid = valid[..., 1:, :] & valid[..., :-1, :]
    horizontal = horizontal.clamp(-1 + 1e-6, 1 - 1e-6).acos()
    vertical = vertical.clamp(-1 + 1e-6, 1 - 1e-6).acos()
    horizontal = horizontal * horizontal_valid
    vertical = vertical * vertical_valid
    adjacent = torch.stack(
        (
            F.pad(horizontal, (0, 1, 0, 0)),
            F.pad(horizontal, (1, 0, 0, 0)),
            F.pad(vertical, (0, 0, 0, 1)),
            F.pad(vertical, (0, 0, 1, 0)),
        )
    )
    angle = adjacent.amax(0)
    target = ((angle - math.radians(2)) / math.radians(18)).clamp(0, 1)
    return target, valid


def crease_supervision_loss(probability, target_shape):
    target, valid = material_fold_target(target_shape.detach())
    probability = probability.clamp(1e-5, 1 - 1e-5)
    positive_weight = 1 + 4 * target
    error = -positive_weight * target * probability.log()
    error = error - (1 - target) * torch.log1p(-probability)
    return (error * valid).sum() / valid.sum().clamp_min(1)


class FoldRegionMap(DenseBackwardUNet):
    """Predict a smooth field plus crease-defined, piecewise-affine corrections.

    All creases and region slopes are predicted from the whole foreground. Up to
    K(K+1)/2+1 regions can have different affine derivatives, while adjoining
    regions share their crease positions. Curved folds require several lines.
    The shared rectifier currently receives a sampled 177 x 121 lattice, so its
    interpolation still limits how precisely a crease reaches the output scan.
    """

    def __init__(self, config=FoldRegionConfig()):
        super().__init__(config)
        channels = config.base_channels
        # Disjoint pooling bins retain coarse location and deterministic CUDA gradients.
        self.crease_encoder = nn.Sequential(
            nn.AvgPool2d(config.input_size // 8),
            nn.Flatten(),
            nn.Linear(16 * channels, 256),
            nn.SiLU(),
            nn.Linear(256, 8 * config.crease_count),
        )
        final = self.crease_encoder[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        initial = final.bias.detach().reshape(config.crease_count, 8)
        initial[:, 0] = torch.arange(config.crease_count) % 3 * (math.pi / 3)
        initial[:, 1] = torch.linspace(-0.4, 0.4, config.crease_count)
        initial[:, 2] = -1

    def describe_mapping(self):
        return {
            **super().describe_mapping(),
            "architecture": "spatial U-Net with crease-defined region slopes",
            "crease_count": self.config.crease_count,
            "global_image_vector_used": True,
            "crease_latent_dimensions": 256,
            "maximum_affine_regions": (
                self.config.crease_count * (self.config.crease_count + 1) // 2 + 1
            ),
            "crease_conditioning": "entire predicted foreground RGB and mask",
            "crease_supervision": "training-only material-domain normal changes",
            "crease_position_continuity": "exact C0 hinge before lattice sampling",
            "crease_slope_continuity": "one-sided derivatives may differ",
            "crease_detection_field_softens_mapping": False,
            "rectifier_representation": "sampled material lattice",
        }

    def encode_fields(self, rgb, mask):
        features = self.spatial_features(rgb, mask)
        coefficients = self.crease_encoder(features)
        coefficients = coefficients.reshape(rgb.shape[0], self.config.crease_count, 8)
        geometry = coefficients[:, :, :3]
        geometry = torch.stack(
            (
                geometry[:, :, 0],
                0.7 * torch.tanh(geometry[:, :, 1]),
                geometry[:, :, 2],
            ),
            dim=-1,
        )
        amplitude = self.config.hinge_displacement * coefficients[:, :, 3:].tanh()
        return self.field(features), geometry, amplitude

    def evaluate_fields(self, encoded, material):
        field, parameters, amplitude = encoded
        smooth = evaluate_paper_field(field, material)
        xy = material + self.config.maximum_displacement * smooth[:, :2].tanh()
        shape = smooth[:, 2:].tanh()
        base = torch.cat((xy, shape), dim=1)
        hinges, probability = crease_hinges(
            material, parameters, self.config.crease_width
        )
        correction = torch.einsum("bkc,bkhw->bchw", amplitude, hinges)
        return base + correction, probability

    def training_predictions_with_folds(self, rgb, mask):
        field, probability = self.evaluate_fields(
            self.encode_fields(rgb, mask), self.material
        )
        return [field], probability

    def predict_field(self, rgb, mask):
        field, _ = self.evaluate_fields(self.encode_fields(rgb, mask), self.material)
        return field
