"""Pinned DocGeoNet geometry; original photograph pixels remain untouched."""

import cv2
import numpy as np
import torch

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid
from .checkpoint import load_strict
from .vendor.model import DocGeoNet
from .vendor.seg import U2NETP


DOCGEONET_SHA256 = "27d7a379a92b4fe5bb347d26ef37da7c9cffbfefb09fcd8705bc9beae26e6146"
SEG_SHA256 = "cb79fdec55a5ed435dc74d8112aa9285d8213bae475022f711c709744fb19dd4"
ANALYSIS_HW = (256, 256)
MAP_HW = (45, 31)


def prepare_rgb(photo):
    if photo.dtype != np.uint8 or photo.ndim != 3 or photo.shape[2] != 3:
        raise ValueError("Expected EXIF-oriented uint8 RGB photograph")

    if min(photo.shape[:2]) < 2:
        raise ValueError("Photograph dimensions must exceed one pixel")

    resized = cv2.resize(
        photo / 255.0, ANALYSIS_HW[::-1], interpolation=cv2.INTER_LINEAR
    )
    return torch.from_numpy(resized.transpose(2, 0, 1).copy()).float().unsqueeze(0)


def backward_map(analysis_xy, source_hw):
    """Published 255/.99, native half-pixel resize/blur, fixed endpoint mesh.

    The 45x31 mesh is an explicit coordinate representation approximation,
    not the full native raster. No image is rectified or resampled here.
    """
    analysis_xy = np.asarray(analysis_xy, dtype=np.float32)
    if analysis_xy.shape != (*ANALYSIS_HW, 2) or not np.isfinite(analysis_xy).all():
        raise ValueError("Expected finite 256x256 backward x/y analysis coordinates")

    height, width = source_hw
    if min(height, width) < 2:
        raise ValueError("Source dimensions must exceed one pixel")

    normalized = (2 * (analysis_xy / 255.0) - 1) * 0.99
    native_channels = []
    for channel in range(2):
        resized = cv2.resize(
            normalized[..., channel], (width, height), interpolation=cv2.INTER_LINEAR
        )
        native_channels.append(cv2.blur(resized, (3, 3)))

    native = np.stack(native_channels, axis=-1)
    normalized_nodes = sample_grid(
        native,
        uv_lattice(MAP_HW),
        alignment="opencv",
        output_hw=source_hw,
    )
    return (normalized_nodes + 1) * 0.5 * [width - 1, height - 1]


def rotate_parameter_grid(grid, turns):
    """Rotate a normalized material domain, not source x/y or photo pixels.

    For one CCW array quarter-turn the represented field is G(1-v, u).
    Odd turns exchange the numbers of endpoint knots: HxW becomes WxH.
    These fields must be compared at common normalized UV queries, never
    by array indices. No interpolation or source-channel rotation occurs.
    """
    grid = np.asarray(grid)
    if grid.ndim != 3 or grid.shape[2] != 2 or min(grid.shape[:2]) < 2:
        raise ValueError("Expected an HxWx2 endpoint coordinate grid")

    if not np.isfinite(grid).all() or not isinstance(turns, int):
        raise ValueError("Expected finite coordinates and integer quarter-turns")

    height, width = grid.shape[:2]
    rotated = np.rot90(grid, turns, axes=(0, 1)).copy()
    expected_hw = (width, height) if turns % 2 else (height, width)
    if rotated.shape != (*expected_hw, 2):
        raise ValueError("Parameter-domain rotation did not exchange endpoint axes")

    return rotated


def align_to_predicted_anchor(grid, anchor_xy, anchor_alignment="endpoints"):
    """Source-only registration, comparing fields at common normalized queries."""
    common_uv = uv_lattice((45, 31))
    anchor_samples = sample_grid(anchor_xy, common_uv, alignment=anchor_alignment)
    if not np.isfinite(anchor_samples).all():
        raise ValueError("Predicted chart anchor is nonfinite")

    candidates = [rotate_parameter_grid(grid, turns) for turns in range(4)]
    distances = []
    for candidate in candidates:
        candidate_samples = sample_grid(candidate, common_uv, alignment="endpoints")
        distances.append(
            float(np.mean(np.linalg.norm(candidate_samples - anchor_samples, axis=-1)))
        )

    turns = int(np.argmin(distances))
    return candidates[turns], {
        "predicted_anchor_c4_turns_ccw": turns,
        "candidate_endpoint_grid_hws": [
            list(candidate.shape[:2]) for candidate in candidates
        ],
        "comparison_uv_lattice_hw": [45, 31],
        "mean_distance_to_predicted_anchor_px": distances,
        "annotation_or_reference_used": False,
        "coordinate_blending": False,
    }


class DocGeoNetPredictor:
    def __init__(
        self,
        checkpoint="artifacts/raw-v4-docgeonet/models/docgeonet.pth",
        segmentation="artifacts/models/seg.pth",
        *,
        device="cuda",
    ):
        self.device = torch.device(device)
        self.geometry = DocGeoNet()
        self.segmentation = U2NETP(3, 1)
        self.receipts = {
            "docgeonet": load_strict(
                self.geometry, checkpoint, DOCGEONET_SHA256, "module."
            ),
            "segmentation": load_strict(
                self.segmentation, segmentation, SEG_SHA256, "model."
            ),
        }
        self.geometry.to(self.device).eval()
        self.segmentation.to(self.device).eval()

    @torch.inference_mode()
    def predict_frame(self, photo):
        image = prepare_rgb(photo).to(self.device)
        probability = self.segmentation(image)[0]
        foreground = (probability > 0.5).float()
        _, _, analysis = self.geometry(foreground * image)
        analysis_xy = analysis[0].permute(1, 2, 0).cpu().numpy()
        probability = probability[0, 0].cpu().numpy().astype(np.float32)
        if not np.isfinite(probability).all():
            raise ValueError("Nonfinite predicted page probabilities")

        return {
            "xy": backward_map(analysis_xy, photo.shape[:2]),
            "grid_alignment": "endpoints",
            "analysis_xy": analysis_xy,
            "probability": probability,
            "diagnostics": {
                "analysis_input_hw": list(ANALYSIS_HW),
                "stored_endpoint_grid_hw": list(MAP_HW),
                "segmentation_foreground_fraction": float((probability > 0.5).mean()),
                "generated_texture": False,
                "illumination_correction": False,
            },
        }
