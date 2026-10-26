"""Predict page proportions from isolated RGB foreground and its boundary."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from oneshotscan.aspect.shape import boundary_samples
from oneshotscan.geometry.compact_grid import GridBlock
from oneshotscan.geometry.foreground import isolate_foreground


SCHEMA = "oneshotscan-foreground-boundary-aspect-v1"
FEATURE_COUNT = 65


@dataclass(frozen=True)
class ImageAspectConfig:
    input_size: int = 256
    width: int = 16
    maximum_log_correction: float = 1.5

    def __post_init__(self):
        if (
            self.input_size not in (128, 256, 384)
            or type(self.width) is not int
            or not 8 <= self.width <= 32
            or not np.isfinite(self.maximum_log_correction)
            or not 0.5 <= self.maximum_log_correction <= 2
        ):
            raise ValueError("Invalid foreground aspect dimensions or correction bound")


def prepare_aspect_inputs(photo, boundary, *, input_size=256):
    """Preserve observed proportions in boundary coordinates before square resizing."""
    prepared = isolate_foreground(photo, boundary, input_size=input_size)
    samples = boundary_samples(boundary["contour_xy"], boundary["corners_xy"])
    row, column = np.nonzero(boundary["mask"])
    extent = np.array([np.ptp(column) + 1, np.ptp(row) + 1], dtype=np.float32)
    center = np.array([(column.min() + column.max()) / 2, (row.min() + row.max()) / 2])
    normalized = (samples - center) / max(float(extent.max()), 1)
    observed_ratio = float(np.clip(extent[0] / extent[1], 0.2, 5))
    features = np.r_[normalized.ravel(), np.log(observed_ratio)].astype(np.float32)

    if features.shape != (FEATURE_COUNT,) or not np.isfinite(features).all():
        raise ValueError(
            "Aspect prediction needs finite foreground boundary coordinates"
        )

    return (
        torch.from_numpy(prepared.rgb.transpose(2, 0, 1).copy()),
        torch.from_numpy(prepared.mask[None].copy()),
        torch.from_numpy(features),
    )


class ImageAspectNet(nn.Module):
    """Use appearance and silhouette cues without camera or ROI inputs."""

    def __init__(self, config=ImageAspectConfig()):
        super().__init__()
        self.config = config
        width = config.width
        self.image_encoder = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1),
            nn.ReLU6(),
            GridBlock(width, 2 * width, stride=2),
            GridBlock(2 * width, 3 * width, stride=2),
            GridBlock(3 * width, 4 * width, stride=2),
            GridBlock(4 * width, 6 * width, dilation=2),
        )
        self.boundary_encoder = nn.Sequential(
            nn.Linear(FEATURE_COUNT - 1, 64),
            nn.ReLU6(),
            nn.Linear(64, 32),
            nn.ReLU6(),
        )
        self.head = nn.Sequential(
            nn.Linear(6 * width + 33, 64),
            nn.ReLU6(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, foreground_rgb, foreground_mask, boundary_features):
        if not torch.jit.is_tracing() and (
            foreground_rgb.ndim != 4
            or tuple(foreground_rgb.shape[1:])
            != (3, self.config.input_size, self.config.input_size)
            or foreground_mask.shape
            != (foreground_rgb.shape[0], 1, *foreground_rgb.shape[2:])
            or boundary_features.shape != (foreground_rgb.shape[0], FEATURE_COUNT)
        ):
            raise ValueError(
                "Image aspect needs aligned foreground RGB, mask and boundary"
            )

        mask = (foreground_mask > 0.5).to(foreground_rgb.dtype)
        image = self.image_encoder(torch.cat((foreground_rgb * mask, mask), 1)).mean(
            (2, 3)
        )
        boundary = self.boundary_encoder(boundary_features[:, :-1])
        observed = boundary_features[:, -1:]
        feature = torch.cat((image, boundary, observed), 1)
        correction = self.config.maximum_log_correction * torch.tanh(self.head(feature))
        return (observed + correction).squeeze(-1).clamp(np.log(0.2), np.log(5))


def predict_image_aspect(model, photo, boundary):
    values = prepare_aspect_inputs(photo, boundary, input_size=model.config.input_size)
    device = next(model.parameters()).device
    tensors = tuple(value[None].to(device) for value in values)
    model.eval()

    with torch.inference_mode():
        ratio = float(torch.exp(model(*tensors))[0].cpu())

    if not np.isfinite(ratio) or not 0.2 - 1e-6 <= ratio <= 5 + 1e-6:
        raise ValueError("Predicted image-only page proportions are outside support")

    return {
        "width_over_height": ratio,
        "observed_foreground_ratio": float(np.exp(values[-1][-1].item())),
        "orientation": "landscape" if ratio > 1 else "portrait",
        "physical_size_mm": None,
        "inference_inputs": ["isolated RGB foreground", "predicted RGB boundary"],
        "camera_intrinsics_used": False,
        "scope": "learned relative page proportions; absolute physical scale remains unknown",
    }


def save_image_aspect_checkpoint(path, model, metadata):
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


def load_image_aspect_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError(
            "Expected photo-only aspect weights; calibrated models are incompatible"
        )

    model = ImageAspectNet(ImageAspectConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]
