"""Ordinary-photo scanning with two capture inputs and installed model assets."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

import torch

from oneshotscan.aspect.model import (
    load_aspect_checkpoint,
    predict_aspect,
    validate_intrinsics,
)
from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from oneshotscan.geometry.rgb_rectification import rectify_rgb


PROJECT = Path(__file__).resolve().parents[3]
ALLOWED_SOURCES = {"doc3d", "uvdoc-raw", "uvdoc"}


@dataclass(frozen=True)
class ModelAssets:
    """Geometry-baseline assets; reference weights are a development option."""

    boundary: Path = PROJECT / "artifacts/oneshotscan-rgb-boundary-3000/best.pt"
    aspect: Path = PROJECT / "artifacts/oneshotscan-aspect-5000/best.pt"
    grid: Path = PROJECT / "artifacts/uvdoc-rgb-upstream/model/best_model.pkl"


@dataclass(frozen=True)
class ScanModelAssets(ModelAssets):
    """Five installation-level assets, independent of an individual capture."""

    grid: Path = PROJECT / "artifacts/oneshotscan-compact-grid-global-16000/best.pt"
    lighting: Path = PROJECT / "artifacts/oneshotscan-sh-3000/best.pt"
    correction: Path = PROJECT / "artifacts/oneshotscan-mobile-correction-6000/best.pt"

    @classmethod
    def from_directory(cls, directory):
        root = Path(directory)
        return cls(
            **{
                name: root / (name + ".pt")
                for name in ("boundary", "aspect", "grid", "lighting", "correction")
            }
        )


def require_assets(assets):
    missing = [str(path) for path in vars(assets).values() if not Path(path).is_file()]

    if missing:
        raise FileNotFoundError(
            "Trained scanner assets are missing: " + ", ".join(missing)
        )


def require_provenance(metadata, stage):
    sources = set(metadata.get("training_sources", []))

    if not sources or not sources <= ALLOWED_SOURCES:
        raise ValueError(f"{stage} assets require Doc3D/UVDoc-only provenance")


class GeometryScanner:
    """Run boundary, aspect and grid prediction followed by source resampling."""

    def __init__(self, assets=ModelAssets(), *, device="cpu", grid_backend="reference"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Execution device must be cpu or cuda")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA scanning requested but unavailable")

        if grid_backend not in {"reference", "compact", "query"}:
            raise ValueError("Grid backend must be reference, compact or query")

        require_assets(assets)
        self.device = device
        self.boundary, self.boundary_metadata = load_boundary_checkpoint(
            assets.boundary
        )
        self.aspect, self.aspect_metadata = load_aspect_checkpoint(assets.aspect)
        self.boundary.to(device).eval()
        self.aspect.to(device).eval()

        if grid_backend in {"compact", "query"}:
            if grid_backend == "compact":
                from oneshotscan.geometry.compact_grid import CompactGridPredictor

                predictor = CompactGridPredictor
            else:
                from oneshotscan.geometry.latent_query import QueryGridPredictor

                predictor = QueryGridPredictor

            self.grid = predictor(assets.grid, device=device)
            require_provenance(self.grid.metadata, "Grid")
        else:
            self.grid = RGBGridPredictor(assets.grid, device=device)

        self.grid_backend = grid_backend
        self.hashes = {
            key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for key, path in vars(assets).items()
        }
        require_provenance(self.boundary_metadata, "Boundary")
        require_provenance(self.aspect_metadata, "Aspect")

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
            "intrinsics_photo_pixels": calibration.tolist(),
            "aspect": aspect,
            "boundary_confidence": boundary["confidence"],
            "grid_backend": grid_backend_name(self.grid_backend),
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


def grid_backend_name(backend):
    return {
        "compact": "compact ordinary-RGB grid",
        "query": "joint boundary/image encoders with continuous material queries",
        "reference": "published UVDoc RGB reference",
    }[backend]


class PhotoScanner:
    """Boundary -> aspect -> grid -> classical warp -> SH -> correction.

    Models and execution device are configured once. Each scan receives only
    the ordinary photo and its intrinsic matrix. Missing trained stages cause
    an error; no random model or marker-assisted fallback is substituted.
    """

    def __init__(
        self, assets=ScanModelAssets(), *, device="cpu", grid_backend="compact"
    ):
        from oneshotscan.lighting.conditioned_illumination import LightingStages

        require_assets(assets)
        self.geometry = GeometryScanner(
            ModelAssets(assets.boundary, assets.aspect, assets.grid),
            device=device,
            grid_backend=grid_backend,
        )
        self.lighting = LightingStages(
            assets.lighting, assets.correction, device=device
        )

    def scan(self, photo, intrinsics):
        start = time.perf_counter()
        result = self.geometry.scan(photo, intrinsics)
        restored = result["restoration"]
        corrected, coefficients = self.lighting.correct(
            restored.result.image, restored.result.valid, result["grid"]
        )
        result["illumination"] = corrected
        result["lighting_coefficients_rgb"] = coefficients
        result["corrected"] = corrected.image
        result["diagnostics"].update(
            illumination_stages_applied=True,
            illumination=corrected.diagnostics,
            model_sha256={**self.geometry.hashes, **self.lighting.hashes},
        )
        result["diagnostics"]["timing_ms"].update(
            illumination=corrected.diagnostics["total_ms"],
            complete_pipeline=1000 * (time.perf_counter() - start),
        )
        return result


def save_scan(directory, result):
    """Save rectification separately from its multiplicative lighting correction."""
    from oneshotscan.data.io import write_json
    from oneshotscan.lighting.illumination_shadow_inference import (
        save_shadow_correction,
    )
    from oneshotscan.pipeline.restoration import save_restoration

    directory = Path(directory)

    if directory.exists() or directory.is_symlink():
        raise FileExistsError("Scan output requires a fresh directory")

    import numpy as np

    shape = result["grid"].get("shape_canonical")

    if shape is None:
        raise ValueError("The complete pipeline needs the compact geometry output")

    save_restoration(directory, result["restoration"])
    save_shadow_correction(directory / "photometric", result["illumination"])
    np.savez_compressed(
        directory / "predictions.npz",
        boundary_xy=result["boundary"]["contour_xy"],
        boundary_corners_xy=result["boundary"]["corners_xy"],
        grid_xy=result["grid"]["xy"],
        shape_canonical=shape,
        diffuse_coefficients_rgb=result["lighting_coefficients_rgb"],
    )
    write_json(directory / "scan.json", result["diagnostics"])
    write_json(
        directory / "lighting.json",
        {
            "diffuse_coefficients_rgb": result["lighting_coefficients_rgb"].tolist(),
            "scope": "relative predicted material frame; diffuse degree-two SH",
        },
    )
