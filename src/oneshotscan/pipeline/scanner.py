"""Ordinary-photo scanning with one capture input and installed model assets."""

from dataclasses import dataclass, fields
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.aspect.image import (
    load_image_aspect_checkpoint,
    predict_image_aspect,
)
from oneshotscan.boundary.model import (
    load_boundary_checkpoint,
    predict_boundary,
)
from oneshotscan.geometry.resample import as_float_image, bilinear_samples
from oneshotscan.geometry.rgb_rectification import rectify_rgb
from oneshotscan.roi.model import load_roi_checkpoint, predict_roi


PROJECT = Path(__file__).resolve().parents[3]
ALLOWED_SOURCES = {"doc3d", "uvdoc-raw", "uvdoc"}


@dataclass(frozen=True)
class ModelAssets:
    """Four geometry-stage assets configured independently of each photograph."""

    boundary: Path = PROJECT / "artifacts/oneshotscan-rgb-boundary-3000/best.pt"
    aspect: Path = PROJECT / "artifacts/oneshotscan-image-aspect-6000-v2/best.pt"
    grid: Path = PROJECT / "artifacts/oneshotscan-forward-uniform-8000-v2/best.pt"
    roi: Path = PROJECT / "artifacts/oneshotscan-roi-foreground-4000-v3/best.pt"

    @classmethod
    def from_directory(cls, directory):
        root = Path(directory)
        return cls(**{field.name: root / (field.name + ".pt") for field in fields(cls)})


@dataclass(frozen=True)
class ScanModelAssets(ModelAssets):
    """Six installation-level assets; incomplete installations fail explicitly."""

    lighting: Path = PROJECT / "artifacts/oneshotscan-raw-rgb-sh-4000/best.pt"
    correction: Path = (
        PROJECT / "artifacts/oneshotscan-raw-sh-roi-correction-8000/best.pt"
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
    """Boundary, isolated foreground/ROI, independent aspect, queries and warp."""

    def __init__(self, assets=ModelAssets(), *, device="cpu", grid_backend="forward"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Execution device must be cpu or cuda")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA scanning requested but unavailable")

        if grid_backend not in {
            "forward",
            "reference",
            "compact",
            "query",
            "recurrent",
            "unet",
            "unet-forward",
            "projective-unet",
            "progressive",
            "joint-inverse",
            "dilated-surface",
            "paper-attention",
            "fold-regions",
            "rectified-residual",
            "local-correspondence",
            "spatial-correspondence",
            "line-field",
            "straight-field",
            "line-followup",
            "straight-followup",
            "differential",
        }:
            raise ValueError(
                "Unknown grid backend; select a supported geometric predictor"
            )

        require_assets(assets)
        self.device = device
        self.boundary, self.boundary_metadata = load_boundary_checkpoint(
            assets.boundary
        )
        self.aspect, self.aspect_metadata = load_image_aspect_checkpoint(assets.aspect)
        self.boundary.to(device).eval()
        self.aspect.to(device).eval()

        if grid_backend == "forward":
            from oneshotscan.geometry.forward_inference import (
                ForwardQueryPredictor,
            )

            self.grid = ForwardQueryPredictor(assets.grid, assets.roi, device=device)
            self.roi = self.grid.roi
            self.roi_metadata = self.grid.roi_metadata
        else:
            self.roi, self.roi_metadata = load_roi_checkpoint(assets.roi)
            self.roi.to(device).eval()

            if grid_backend == "compact":
                from oneshotscan.geometry.compact_grid import (
                    CompactGridPredictor,
                )

                self.grid = CompactGridPredictor(assets.grid, device=device)
            elif grid_backend == "query":
                from oneshotscan.geometry.latent_query import QueryGridPredictor

                self.grid = QueryGridPredictor(assets.grid, device=device)
            elif grid_backend in {
                "unet",
                "unet-forward",
                "projective-unet",
                "progressive",
                "joint-inverse",
                "dilated-surface",
                "paper-attention",
                "fold-regions",
                "rectified-residual",
                "local-correspondence",
                "spatial-correspondence",
                "line-field",
                "straight-field",
                "line-followup",
                "straight-followup",
                "differential",
            }:
                from oneshotscan.geometry.dense_map import (
                    DenseBackwardUNet,
                    DenseForwardUNet,
                )
                from oneshotscan.geometry.differential_map import (
                    DifferentialBackwardMap,
                )
                from oneshotscan.geometry.dilated_surface import DilatedSurfaceMap
                from oneshotscan.geometry.joint_inverse import JointInverseMap
                from oneshotscan.geometry.fold_regions import FoldRegionMap
                from oneshotscan.geometry.line_conditioned import (
                    LineConditionedResidualMap,
                )
                from oneshotscan.geometry.line_field import LineFieldMap
                from oneshotscan.geometry.straight_field import StraightFieldMap
                from oneshotscan.geometry.local_correspondence import (
                    LocalCorrespondenceMap,
                )
                from oneshotscan.geometry.spatial_correspondence import (
                    SpatialCorrespondenceMap,
                )
                from oneshotscan.geometry.map_inference import (
                    DenseGridPredictor,
                )
                from oneshotscan.geometry.paper_attention import (
                    PaperAttentionMap,
                )
                from oneshotscan.geometry.rectified_residual import (
                    RectifiedResidualMap,
                )

                from oneshotscan.geometry.projective_map import ProjectiveBackwardMap
                from oneshotscan.geometry.progressive_map import ProgressiveMap

                self.grid = DenseGridPredictor(assets.grid, device=device)
                model_types = {
                    "dilated-surface": DilatedSurfaceMap,
                    "unet": DenseBackwardUNet,
                    "unet-forward": DenseForwardUNet,
                    "projective-unet": ProjectiveBackwardMap,
                    "progressive": ProgressiveMap,
                    "joint-inverse": JointInverseMap,
                    "paper-attention": PaperAttentionMap,
                    "fold-regions": FoldRegionMap,
                    "rectified-residual": RectifiedResidualMap,
                    "local-correspondence": LocalCorrespondenceMap,
                    "spatial-correspondence": SpatialCorrespondenceMap,
                    "line-field": LineFieldMap,
                    "straight-field": StraightFieldMap,
                    "line-followup": LineConditionedResidualMap,
                    "straight-followup": LineConditionedResidualMap,
                    "differential": DifferentialBackwardMap,
                }

                if type(self.grid.model) is not model_types[grid_backend]:
                    raise ValueError(
                        "Dense mapping checkpoint direction or architecture differs "
                        "from its backend"
                    )

                if grid_backend in {"line-followup", "straight-followup"}:
                    expected_kind = (
                        "horizontal"
                        if grid_backend == "line-followup"
                        else "unoriented"
                    )

                    if self.grid.model.detector_kind != expected_kind:
                        raise ValueError(
                            "Straight-content checkpoint detector differs from its backend"
                        )
            elif grid_backend == "recurrent":
                from oneshotscan.geometry.recurrent_inference import (
                    RecurrentGridPredictor,
                )

                self.grid = RecurrentGridPredictor(assets.grid, device=device)
            else:
                from oneshotscan.geometry.rgb_grid import RGBGridPredictor

                self.grid = RGBGridPredictor(assets.grid, device=device)

        self.grid_backend = grid_backend
        self.hashes = {
            key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for key, path in vars(assets).items()
        }
        require_provenance(self.boundary_metadata, "Boundary")
        require_provenance(self.aspect_metadata, "Aspect")
        require_provenance(self.roi_metadata, "ROI")

        if grid_backend != "reference":
            require_provenance(self.grid.metadata, "Grid")

    def scan(self, photo):
        photo = as_float_image(photo)

        if photo.ndim != 3 or photo.shape[-1] != 3 or min(photo.shape[:2]) < 32:
            raise ValueError("Scanning requires an ordinary RGB photo")

        start = time.perf_counter()
        boundary = predict_boundary(self.boundary, photo)
        boundary_at = time.perf_counter()
        roi = predict_roi(self.roi, photo, boundary)
        roi_at = time.perf_counter()
        aspect = predict_image_aspect(self.aspect, photo, boundary)
        aspect_at = time.perf_counter()

        if self.grid_backend == "forward":
            grid = self.grid.predict(photo, boundary, roi_prediction=roi)
        else:
            grid = self.grid.predict(photo, boundary, aspect["width_over_height"])

        grid_at = time.perf_counter()
        restored = rectify_rgb(photo, boundary, grid, aspect["width_over_height"])
        valid = restored.result.valid
        coordinates = restored.backward.xy.copy()
        coordinates[~valid] = 0
        rectified_roi, _ = bilinear_samples(roi["heatmap"], coordinates)
        rectified_roi = np.clip(rectified_roi, roi["positive_floor"], 1) * valid
        completed = time.perf_counter()
        diagnostics = {
            "capture_inputs": ["ordinary unmarked RGB photo"],
            "marker_channel_used": False,
            "ground_truth_used": False,
            "camera_intrinsics_used": False,
            "camera_intrinsics_predicted": False,
            "aspect": aspect,
            "boundary_confidence": boundary["confidence"],
            "roi": {
                "outside_boundary": roi["outside_boundary"],
                "inside_boundary": roi["inside_boundary"],
                "uses_aspect_prediction": roi["uses_aspect_prediction"],
            },
            "grid_backend": grid_backend_name(self.grid_backend),
            "model_sha256": self.hashes,
            "device": self.device,
            "timing_ms": {
                "boundary": 1000 * (boundary_at - start),
                "foreground_and_roi": 1000 * (roi_at - boundary_at),
                "aspect": 1000 * (aspect_at - roi_at),
                "grid": 1000 * (grid_at - aspect_at),
                "geometric_resampling": 1000 * (completed - grid_at),
                "geometry_total": 1000 * (completed - start),
            },
            "mobile_latency_measured": False,
            "illumination_stages_applied": False,
        }

        if self.grid_backend == "forward":
            diagnostics["coordinate_queries"] = grid["diagnostics"]
        elif self.grid_backend in {"recurrent", "unet", "unet-forward"}:
            diagnostics["coordinate_mapping"] = grid["diagnostics"]

        return {
            "restoration": restored,
            "boundary": boundary,
            "grid": grid,
            "aspect": aspect,
            "roi": roi,
            "rectified_roi": rectified_roi.astype(np.float32),
            "diagnostics": diagnostics,
        }


def grid_backend_name(backend):
    return {
        "forward": "joint image/boundary encoders: IMAGE xy to PAPER uv, learned ROI sampling",
        "compact": "compact ordinary-RGB grid comparison",
        "query": "backward-query comparison: PAPER uv to IMAGE xy",
        "recurrent": "cached RGB features with recurrent PAPER uv to IMAGE xy refinement",
        "unet": "direct spatial U-Net PAPER uv to IMAGE xy sampling map",
        "unet-forward": "image-aligned U-Net IMAGE xy to PAPER uv with classical inversion",
        "projective-unet": "projective-normalized spatial PAPER uv to IMAGE xy map",
        "progressive": "spatial recurrent feature warping and learned residual upsampling",
        "joint-inverse": "joint forward/backward coordinate fields with safeguarded inversion",
        "dilated-surface": "dilated spatial features with separate mapping and surface heads",
        "paper-attention": "paper-query cross-attention with source-aligned refinement",
        "fold-regions": "crease-defined continuous geometric regions",
        "rectified-residual": "source-coordinate residuals from coarsely rectified RGB",
        "local-correspondence": "local source-location heatmaps around coarse geometry",
        "spatial-correspondence": "global source-location distributions with spatial refinement",
        "line-field": "horizontal-structure directions with classical integration",
        "straight-field": "arbitrary-direction straight-content traces with classical fitting",
        "line-followup": "source-coordinate refinement conditioned on predicted text lines",
        "straight-followup": "source-coordinate refinement conditioned on unoriented straight content",
        "differential": "map derivatives with classical screened Poisson integration",
        "reference": "published UVDoc RGB reference comparison",
    }[backend]


class PhotoScanner:
    """Scan one ordinary photograph with installation-level model configuration.

    Missing stages and incompatible calibrated weights cause an error. The
    pipeline never supplies artificial camera metadata or random model weights.
    """

    def __init__(
        self, assets=ScanModelAssets(), *, device="cpu", grid_backend="forward"
    ):
        from oneshotscan.lighting.roi_correction import RawLightingStages

        require_assets(assets)
        self.geometry = GeometryScanner(
            ModelAssets(assets.boundary, assets.aspect, assets.grid, assets.roi),
            device=device,
            grid_backend=grid_backend,
        )
        self.lighting = RawLightingStages(
            assets.lighting, assets.correction, device=device
        )

    def scan(self, photo):
        start = time.perf_counter()
        result = self.geometry.scan(photo)
        restored = result["restoration"]
        corrected, coefficients = self.lighting.correct(
            photo,
            restored.result.image,
            restored.result.valid,
            result["grid"],
            result["rectified_roi"],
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
    """Save source-pixel replay, gain-field replay and predicted intermediate maps."""
    from oneshotscan.data.io import write_json
    from oneshotscan.lighting.illumination_shadow_inference import (
        save_shadow_correction,
    )
    from oneshotscan.pipeline.restoration import save_restoration

    directory = Path(directory)

    if directory.exists() or directory.is_symlink():
        raise FileExistsError("Scan output requires a fresh directory")

    shape = result["grid"].get("shape_canonical")

    if shape is None:
        raise ValueError("The complete pipeline needs predicted relative geometry")

    save_restoration(directory, result["restoration"])
    save_shadow_correction(directory / "photometric", result["illumination"])
    arrays = {
        "boundary_xy": result["boundary"]["contour_xy"],
        "boundary_corners_xy": result["boundary"]["corners_xy"],
        "grid_xy": result["grid"]["xy"],
        "shape_canonical": shape,
        "roi_heatmap_photo": result["roi"]["heatmap"],
        "roi_heatmap_scan": result["rectified_roi"],
        "diffuse_coefficients_rgb": result["lighting_coefficients_rgb"],
    }

    for key in (
        "image_query_xy",
        "predicted_paper_uv",
        "source_xy_unit",
        "paper_lattice_uv",
    ):
        if key in result["grid"]:
            arrays[key] = result["grid"][key]

    np.savez_compressed(directory / "predictions.npz", **arrays)

    if "image_query_xy" in arrays:
        write_json(directory / "sampling.json", result["grid"]["diagnostics"])

    write_json(directory / "scan.json", result["diagnostics"])
    write_json(
        directory / "lighting.json",
        {
            "diffuse_coefficients_rgb": result["lighting_coefficients_rgb"].tolist(),
            "scope": "relative predicted material frame; diffuse degree-two SH",
            "prediction_input": "original unmarked RGB photo only",
        },
    )
