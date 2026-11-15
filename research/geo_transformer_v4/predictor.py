"""Original DocTr geometry only, with original-RGB-independent coordinates."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid
from .checkpoint import load_strict
from .vendor.geotr import GeoTr
from .vendor.seg import U2NETP


GEOTR_SHA256 = "83379101c03bb76195a9b8e2e03d906ceec102fea8738aa4190477c58032bccb"
SEG_SHA256 = "cb79fdec55a5ed435dc74d8112aa9285d8213bae475022f711c709744fb19dd4"
MAP_HW = (289, 289)


def prepare_rgb(photo):
    if photo.dtype != np.uint8 or photo.ndim != 3 or photo.shape[2] != 3:
        raise ValueError("Expected EXIF-oriented uint8 RGB photograph")

    if min(photo.shape[:2]) < 2:
        raise ValueError("Photograph dimensions must exceed one pixel")

    # Upstream divides uint8 into float64 before OpenCV resize, then casts.
    resized = cv2.resize(photo / 255.0, (288, 288), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(resized.transpose(2, 0, 1).copy()).float().unsqueeze(0)


def backward_map(analysis_xy, source_hw):
    """Preserve published .99/286.8, native half-pixel resize and 3x3 blur.

    Store this coordinate field on a fixed endpoint lattice, not native-size
    RGB. This is a disclosed coordinate representation approximation; the
    final scan still samples the original photograph exactly once.
    """
    analysis_xy = np.asarray(analysis_xy, dtype=np.float32)
    if analysis_xy.shape != (288, 288, 2) or not np.isfinite(analysis_xy).all():
        raise ValueError("Expected finite 288x288 backward x/y analysis coordinates")

    height, width = source_hw
    if min(height, width) < 2:
        raise ValueError("Source dimensions must exceed one pixel")

    normalized = (2 * (analysis_xy / 286.8) - 1) * 0.99
    native = cv2.resize(normalized, (width, height), interpolation=cv2.INTER_LINEAR)
    native = cv2.blur(native, (3, 3))
    field = torch.from_numpy(native).permute(2, 0, 1).unsqueeze(0)
    field = F.interpolate(field, size=MAP_HW, mode="bilinear", align_corners=True)
    normalized = field[0].permute(1, 2, 0).numpy().astype(np.float64)

    return (normalized + 1) * 0.5 * [width - 1, height - 1]


def align_to_predicted_anchor(grid, anchor_xy, anchor_alignment="endpoints"):
    """Source-only C4 domain registration; never takes an annotation/reference.

    This does not blend coordinates or select a model. The separate raw arm
    remains available. A tie selects the earliest quarter-turn globally.
    """
    lattice = uv_lattice((45, 31))
    anchor = sample_grid(anchor_xy, lattice, alignment=anchor_alignment)
    if not np.isfinite(anchor).all():
        raise ValueError("Predicted chart anchor is nonfinite")

    candidates = [np.rot90(grid, turns).copy() for turns in range(4)]
    distances = [
        float(
            np.mean(np.linalg.norm(sample_grid(candidate, lattice) - anchor, axis=-1))
        )
        for candidate in candidates
    ]
    turns = int(np.argmin(distances))

    return candidates[turns], {
        "predicted_anchor_c4_turns_ccw": turns,
        "mean_distance_to_predicted_anchor_px": distances,
        "annotation_or_reference_used": False,
        "coordinate_blending": False,
    }


class GeoTrPredictor:
    def __init__(
        self,
        checkpoint="artifacts/raw-v4-geotr/models/geotr.pth",
        segmentation="artifacts/models/seg.pth",
        *,
        device="cuda",
    ):
        self.device = torch.device(device)
        self.geometry = GeoTr(num_attn_layers=6)
        self.segmentation = U2NETP(3, 1)
        self.receipts = {
            "geotr": load_strict(self.geometry, checkpoint, GEOTR_SHA256, "module."),
            "segmentation": load_strict(
                self.segmentation, segmentation, SEG_SHA256, "model."
            ),
        }
        self.geometry.to(self.device).eval()
        self.segmentation.to(self.device).eval()

    @torch.inference_mode()
    def predict_frame(self, photo):
        image = prepare_rgb(photo).to(self.device)
        foreground = (self.segmentation(image)[0] > 0.5).float()
        analysis_xy = self.geometry(foreground * image)[0].permute(1, 2, 0)
        xy = backward_map(analysis_xy.cpu().numpy(), photo.shape[:2])

        return {
            "xy": xy,
            "grid_alignment": "endpoints",
            "analysis_xy": analysis_xy.cpu().numpy(),
            "diagnostics": {
                "analysis_input_hw": [288, 288],
                "stored_endpoint_grid_hw": list(MAP_HW),
                "segmentation_foreground_fraction": float(foreground.mean().item()),
                "generated_texture": False,
                "illumination_correction": False,
            },
        }
