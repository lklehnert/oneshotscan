"""Ordinary-photo scanner; per-capture inputs are RGB pixels and intrinsics."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import torch

from oneshotscan.aspect_model import (
    load_aspect_checkpoint,
    predict_aspect,
    validate_intrinsics,
)
from oneshotscan.boundary_model import load_boundary_checkpoint, predict_boundary
from oneshotscan.resample import as_float_image
from oneshotscan.rgb_grid import RGBGridPredictor
from oneshotscan.rgb_rectification import rectify_rgb


PROJECT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelAssets:
    """Installation-level model assets; these are not capture parameters."""

    boundary: Path = PROJECT / "artifacts/oneshotscan-rgb-boundary-3000/best.pt"
    aspect: Path = PROJECT / "artifacts/oneshotscan-aspect-5000/best.pt"
    grid: Path = PROJECT / "artifacts/uvdoc-rgb-upstream/model/best_model.pkl"


class GeometryScanner:
    """Run models 1–3 and classical resampling without marker or label access."""

    def __init__(self, assets=ModelAssets(), *, device="cpu"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Execution device must be cpu or cuda")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA scanning requested but unavailable")

        self.device = device
        self.boundary, self.boundary_metadata = load_boundary_checkpoint(
            assets.boundary
        )
        self.aspect, self.aspect_metadata = load_aspect_checkpoint(assets.aspect)
        self.boundary.to(device).eval()
        self.aspect.to(device).eval()
        self.grid = RGBGridPredictor(assets.grid, device=device)
        self.hashes = {
            key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for key, path in vars(assets).items()
        }

        for metadata in (self.boundary_metadata, self.aspect_metadata):
            sources = set(metadata.get("training_sources", []))

            if not sources or not sources <= {"doc3d", "uvdoc-raw", "uvdoc"}:
                raise ValueError("RGB scanner assets require Doc3D/UVDoc provenance")

    def scan(self, photo, intrinsics):
        photo = as_float_image(photo)
        calibration = validate_intrinsics(intrinsics)

        if photo.ndim != 3 or photo.shape[-1] != 3 or min(photo.shape[:2]) < 32:
            raise ValueError("Scanning requires an ordinary RGB photo")

        start = time.perf_counter()
        boundary = predict_boundary(self.boundary, photo)
        boundary_at = time.perf_counter()
        aspect = predict_aspect(self.aspect, boundary, calibration)
        aspect_at = time.perf_counter()
        grid = self.grid.predict(photo, boundary, aspect["width_over_height"])
        grid_at = time.perf_counter()
        restored = rectify_rgb(photo, boundary, grid, aspect["width_over_height"])
        completed = time.perf_counter()
        diagnostics = {
            "capture_inputs": [
                "ordinary RGB photo",
                "camera intrinsics in photo pixels",
            ],
            "marker_channel_used": False,
            "ground_truth_used": False,
            "aspect": aspect,
            "boundary_confidence": boundary["confidence"],
            "model_sha256": self.hashes,
            "device": self.device,
            "timing_ms": {
                "boundary": 1000 * (boundary_at - start),
                "aspect": 1000 * (aspect_at - boundary_at),
                "grid": 1000 * (grid_at - aspect_at),
                "geometric_resampling": 1000 * (completed - grid_at),
                "geometry_total": 1000 * (completed - start),
            },
            "mobile_latency_measured": False,
            "illumination_stages_applied": False,
        }
        return {
            "restoration": restored,
            "boundary": boundary,
            "grid": grid,
            "aspect": aspect,
            "diagnostics": diagnostics,
        }
