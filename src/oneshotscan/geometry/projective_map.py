"""Boundary-normalized RGB geometry with an independently trained residual map."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.boundary.model import contour_corners
from oneshotscan.geometry.dense_map import DenseBackwardUNet, DenseMapConfig


@dataclass(frozen=True)
class ProjectiveMapConfig(DenseMapConfig):
    grid_rows: int = 177
    grid_cols: int = 121
    canonical_padding: float = 0.025

    def __post_init__(self):
        super().__post_init__()

        if (
            type(self.canonical_padding) not in {int, float}
            or not math.isfinite(self.canonical_padding)
            or not 0 <= self.canonical_padding <= 0.25
        ):
            raise ValueError("Canonical padding must be finite and within [0, 0.25]")


def pole_free(homography, extent):
    """Check the whole bounded prediction rectangle for a projective pole."""
    corners = np.array(
        [
            [-extent, -extent, 1],
            [extent, -extent, 1],
            [extent, extent, 1],
            [-extent, extent, 1],
        ],
        dtype=np.float64,
    )
    denominator = corners @ homography[2]

    return bool(
        np.isfinite(homography).all()
        and abs(np.linalg.det(homography)) > 1e-10
        and (denominator > 0).all()
        and denominator.min() >= 0.05 * denominator.max()
    )


def mask_homographies(mask, *, padding, prediction_extent):
    """Map canonical [-1, 1] coordinates back to the input RGB frame.

    The quadrilateral and support bounds come entirely from the predicted mask.
    Bounding every external contour retains protruding folds and disconnected
    foreground support. Unsafe perspective transforms fall back to the input
    frame; this leaves the independent network responsible for the deformation.
    """
    if (
        mask.ndim != 4
        or mask.shape[1] != 1
        or min(mask.shape[-2:]) < 8
        or not torch.isfinite(mask).all()
        or not math.isfinite(padding)
        or not 0 <= padding <= 0.25
        or not math.isfinite(prediction_extent)
        or prediction_extent < 1
    ):
        raise ValueError("Canonicalization needs finite B1HW masks and valid bounds")

    masks = (mask.detach().cpu().numpy()[:, 0] > 0.5).astype(np.uint8)
    height, width = masks.shape[-2:]
    normalize = np.array(
        [[2 / (width - 1), 0, -1], [0, 2 / (height - 1), -1], [0, 0, 1]],
        dtype=np.float64,
    )
    destination = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    transforms = []
    accepted = []

    for selected in masks:
        if selected.sum() < 16:
            raise ValueError("Canonicalization needs at least 16 foreground pixels")

        contours, _ = cv2.findContours(
            selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour = max(contours, key=cv2.contourArea)
        transform = np.eye(3, dtype=np.float64)
        valid = False

        if cv2.contourArea(contour) >= 4:
            corners = contour_corners(contour).astype(np.float32)
            image_to_paper = cv2.getPerspectiveTransform(corners, destination)
            support = np.concatenate(contours)[:, 0].astype(np.float64)
            homogeneous = np.column_stack((support, np.ones(len(support))))
            projected = homogeneous @ image_to_paper.T
            denominator = projected[:, 2]

            if (denominator > 1e-8).all():
                projected = projected[:, :2] / denominator[:, None]
                low = projected.min(axis=0)
                high = projected.max(axis=0)
                span = high - low

                if np.isfinite(span).all() and (span > 1e-6).all():
                    low = low - padding * span
                    high = high + padding * span
                    canonical_to_paper = np.array(
                        [
                            [(high[0] - low[0]) / 2, 0, (high[0] + low[0]) / 2],
                            [0, (high[1] - low[1]) / 2, (high[1] + low[1]) / 2],
                            [0, 0, 1],
                        ],
                        dtype=np.float64,
                    )

                    try:
                        candidate = (
                            normalize
                            @ np.linalg.inv(image_to_paper)
                            @ canonical_to_paper
                        )

                        if abs(candidate[2, 2]) > 1e-10:
                            candidate /= candidate[2, 2]
                            valid = pole_free(candidate, prediction_extent)

                            if valid:
                                transform = candidate
                    except np.linalg.LinAlgError:
                        valid = False

        transforms.append(transform)
        accepted.append(valid)

    transform_dtype = mask.dtype if mask.is_floating_point() else torch.float32
    transforms = torch.as_tensor(
        np.stack(transforms), dtype=transform_dtype, device=mask.device
    )
    return transforms, tuple(accepted)


def transform_normalized(points, homographies):
    """Apply a per-image homography while preserving coordinate gradients."""
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    mapped = torch.einsum("bij,bhwj->bhwi", homographies, homogeneous)
    return mapped[..., :2] / mapped[..., 2:]


class ProjectiveBackwardMap(nn.Module):
    def __init__(self, config=ProjectiveMapConfig()):
        super().__init__()
        self.config = config
        self.residual = DenseBackwardUNet(config)
        self.register_buffer("material", self.residual.material.clone())
        row, column = torch.meshgrid(
            torch.linspace(-1, 1, config.input_size),
            torch.linspace(-1, 1, config.input_size),
            indexing="ij",
        )
        self.register_buffer(
            "canonical_pixels",
            torch.stack((column, row), dim=-1)[None],
            persistent=False,
        )
        self.last_projective_acceptance = ()

    def describe_mapping(self):
        return {
            "architecture": "projective-canonicalized RGB residual U-Net",
            "mapping_direction": "paper UV to source-photo XY",
            "initialization": "independent weights; no pretrained coarse mapper",
            "canonical_pose_source": "predicted foreground mask only",
            "canonical_padding": self.config.canonical_padding,
            "projective_normalization_accepted": list(self.last_projective_acceptance),
            "global_image_vector_used": False,
            "spatial_skip_connections_used": True,
            "coordinate_query_model_used": False,
            "coordinate_channels": self.config.coordinate_channels,
            "global_spatial_attention_layers": self.config.attention_layers,
            "attention_position": self.config.attention_position,
            "learned_rgb_output": False,
        }

    @torch.no_grad()
    def canonicalize(self, rgb, mask):
        expected = (3, self.config.input_size, self.config.input_size)

        if (
            rgb.ndim != 4
            or tuple(rgb.shape[1:]) != expected
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[-2:])
            or not rgb.is_floating_point()
            or mask.device != rgb.device
            or not torch.isfinite(rgb).all()
        ):
            raise ValueError("Canonicalization needs matched finite RGB and B1HW masks")

        homographies, accepted = mask_homographies(
            mask.to(rgb.dtype),
            padding=self.config.canonical_padding,
            prediction_extent=1 + 2 * self.config.maximum_displacement + 0.05,
        )
        pixels = self.canonical_pixels.expand(rgb.shape[0], -1, -1, -1)
        locations = transform_normalized(pixels, homographies)
        binary_mask = (mask > 0.5).to(rgb.dtype)
        canonical_rgb = F.grid_sample(
            rgb * binary_mask,
            locations,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        canonical_mask = F.grid_sample(
            binary_mask,
            locations,
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )
        self.last_projective_acceptance = accepted
        return canonical_rgb, canonical_mask, homographies

    def predict_field(self, rgb, mask):
        canonical_rgb, canonical_mask, homographies = self.canonicalize(rgb, mask)
        field = self.residual.predict_field(canonical_rgb, canonical_mask)
        canonical_xy = 2 * field[:, :2].permute(0, 2, 3, 1) - 1
        source_xy = (transform_normalized(canonical_xy, homographies) + 1) / 2
        return torch.cat((source_xy.permute(0, 3, 1, 2), field[:, 2:]), dim=1)

    def training_predictions(self, rgb, mask):
        return [self.predict_field(rgb, mask)]

    def forward(self, rgb, mask):
        field = self.predict_field(rgb, mask)
        return field[:, :2], field[:, 2:]


def save_projective_checkpoint(path, model, metadata):
    torch.save(
        {
            "format": "oneshotscan-projective-map-v1",
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        Path(path),
    )


def load_projective_payload(payload):
    model = ProjectiveBackwardMap(ProjectiveMapConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), payload.get("metadata", {})
