"""A smooth image-space sampling heatmap from the isolated RGB foreground."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.compact_grid import GridBlock
from oneshotscan.geometry.foreground import isolate_foreground


SCHEMA = "oneshotscan-foreground-roi-v1"


@dataclass(frozen=True)
class ROIConfig:
    input_size: int = 256
    width: int = 12
    positive_floor: float = 1e-4
    smoothing_kernel: int = 7

    def __post_init__(self):
        if type(self.input_size) is not int or self.input_size not in (
            128,
            256,
            384,
            512,
        ):
            raise ValueError("ROI input size must be 128, 256, 384 or 512")

        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or not 8 <= self.width <= 32
            or not np.isfinite(self.positive_floor)
            or not 1e-5 <= self.positive_floor <= 0.1
            or not isinstance(self.smoothing_kernel, int)
            or isinstance(self.smoothing_kernel, bool)
            or not 1 <= self.smoothing_kernel <= 15
            or self.smoothing_kernel % 2 != 1
        ):
            raise ValueError("ROI width, positive floor or smoothing kernel is invalid")


class ForegroundROINet(nn.Module):
    """Predict positive foreground scores; the mask fixes their exact support."""

    def __init__(self, config=ROIConfig()):
        super().__init__()
        self.config = config
        width = config.width
        self.stem = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1), nn.ReLU6()
        )
        self.down = GridBlock(width, 2 * width, stride=2)
        self.context = nn.Sequential(
            GridBlock(2 * width, 4 * width, stride=2),
            GridBlock(4 * width, 4 * width, dilation=2),
            GridBlock(4 * width, 4 * width, dilation=4),
        )
        self.middle = GridBlock(6 * width, 2 * width)
        self.fine = GridBlock(3 * width, width)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.bias)

    def forward(self, rgb, mask):
        if not torch.jit.is_tracing() and (
            rgb.ndim != 4
            or tuple(rgb.shape[1:])
            != (3, self.config.input_size, self.config.input_size)
            or mask.shape != (rgb.shape[0], 1, *rgb.shape[2:])
        ):
            raise ValueError("ROI prediction needs configured RGB and B1HW page mask")

        inside = (mask > 0.5).to(rgb.dtype)
        feature = self.stem(torch.cat((rgb * inside, inside), dim=1))
        middle = self.down(feature)
        context = self.context(middle)
        context = F.interpolate(
            context, size=middle.shape[-2:], mode="bilinear", align_corners=False
        )
        middle = self.middle(torch.cat((context, middle), dim=1))
        middle = F.interpolate(
            middle, size=feature.shape[-2:], mode="bilinear", align_corners=False
        )
        logits = self.head(self.fine(torch.cat((middle, feature), dim=1)))
        kernel = self.config.smoothing_kernel
        logits = F.avg_pool2d(logits, kernel, stride=1, padding=kernel // 2)
        logits = F.interpolate(
            logits, size=rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        floor = self.config.positive_floor
        return (floor + (1 - floor) * torch.sigmoid(logits)) * inside


def save_roi_checkpoint(path, model, metadata):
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


def load_roi_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected a foreground ROI checkpoint")

    model = ForegroundROINet(ROIConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def predict_roi(model, photo, boundary):
    """Use only predicted foreground RGB/mask; aspect and geometry are unnecessary."""
    prepared = isolate_foreground(photo, boundary, input_size=model.config.input_size)
    device = next(model.parameters()).device
    rgb = torch.from_numpy(prepared.rgb.transpose(2, 0, 1).copy())[None].to(device)
    mask = torch.from_numpy(prepared.mask.copy())[None, None].to(device)

    with torch.inference_mode():
        heatmap = model(rgb, mask)[0, 0].cpu().numpy()

    projected = prepared.heatmap_to_photo(
        heatmap, boundary["mask"], positive_floor=model.config.positive_floor
    )
    return {
        "heatmap": projected,
        "foreground_heatmap": heatmap,
        "foreground": prepared,
        "source": "learned from isolated RGB foreground",
        "outside_boundary": "exactly zero after smoothing and projection",
        "inside_boundary": "strictly positive, including cold regions",
        "positive_floor": model.config.positive_floor,
        "uses_aspect_prediction": False,
        "uses_geometry_prediction": False,
    }
