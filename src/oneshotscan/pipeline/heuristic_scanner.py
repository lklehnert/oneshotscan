"""An ordinary-RGB scanner with no learned models or checkpoint inputs."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from oneshotscan.geometry.heuristic_evidence import (
    PageEvidence,
    extract_page_evidence,
    rgb_u8,
)
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.resample import as_float_image, resample_bilinear_tiled
from oneshotscan.geometry.ribbon_geometry import RibbonFit, fit_ribbon


@dataclass(frozen=True)
class HeuristicScan:
    evidence: PageEvidence
    geometry: RibbonFit
    backward: BackwardMap
    scan: np.ndarray
    illumination: np.ndarray
    corrected: np.ndarray
    diagnostics: dict


def classical_illumination(scan, valid):
    """Estimate a bright-pixel envelope; this does not identify physical albedo."""
    image = np.asarray(scan, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or valid.shape != image.shape[:2]
        or not valid.any()
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.max() > 1
    ):
        raise ValueError("Illumination estimation needs a valid RGB scan in [0, 1]")

    diameter = max(9, round(min(image.shape[:2]) / 30) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    working = image.copy()
    working[~valid] = 1
    envelope = cv2.morphologyEx(working, cv2.MORPH_CLOSE, kernel)
    envelope = cv2.GaussianBlur(envelope, (0, 0), diameter / 3)
    white = np.quantile(envelope[valid], 0.98, axis=0)
    field = envelope / np.maximum(white, 0.05)
    gain = np.clip(1 / np.maximum(field, 0.1), 0.5, 2.5)
    corrected = np.clip(image * gain, 0, 1)
    corrected[~valid] = 1
    return field.astype(np.float32), corrected.astype(np.float32)


def _output_shape(camera, maximum_edge):
    grid = camera.grid((45, 45))
    along = np.linalg.norm(np.diff(grid, axis=1), axis=-1) * 44
    across = np.linalg.norm(np.diff(grid, axis=0), axis=-1) * 44 / camera.height
    density = max(float(np.quantile(along, 0.95)), float(np.quantile(across, 0.95)))
    width = max(32, round(density))
    height = max(32, round(density * camera.height))

    if max(height, width) > maximum_edge:
        scale = maximum_edge / max(height, width)
        height = max(32, round(height * scale))
        width = max(32, round(width * scale))

    return height, width


def _validate_projected_grid(camera):
    grid = camera.grid((65, 65))
    upper_left = grid[:-1, :-1]
    upper_right = grid[:-1, 1:]
    lower_left = grid[1:, :-1]
    lower_right = grid[1:, 1:]
    horizontal = [upper_right - upper_left, lower_right - lower_left]
    vertical = [lower_left - upper_left, lower_right - upper_right]
    determinants = []

    for across in horizontal:
        for down in vertical:
            determinants.append(
                across[..., 0] * down[..., 1] - across[..., 1] * down[..., 0]
            )

    if np.any(np.asarray(determinants) <= 1e-8):
        raise ValueError("The fitted sheet has folded-over or degenerate image cells")


def _predicted_footprint_coverage(camera, evidence):
    grid = camera.grid((65, 65))
    contour = np.concatenate(
        (grid[0], grid[1:, -1], grid[-1, -2::-1], grid[-2:0:-1, 0])
    )
    footprint = np.zeros(evidence.mask.shape, dtype=np.uint8)
    cv2.fillPoly(footprint, [np.rint(contour).astype(np.int32)], 1)
    overlap = np.count_nonzero((footprint > 0) & evidence.mask)
    return float(overlap / max(np.count_nonzero(evidence.mask), 1))


def scan_heuristic(
    photo,
    *,
    feature_edge=1400,
    strips=16,
    max_nfev=180,
    maximum_output_edge=4000,
    focal_seeds=(0.7, 1.4, 2.8),
):
    """Infer a complete page from RGB, fit its geometry, and sample source pixels."""
    started = perf_counter()
    feature_photo = rgb_u8(photo)
    source = as_float_image(photo, copy=False)
    photo = feature_photo

    if not isinstance(maximum_output_edge, int) or maximum_output_edge < 128:
        raise ValueError("The maximum output edge must be an integer >=128")

    evidence = extract_page_evidence(photo, maximum_edge=feature_edge)
    evidence_seconds = perf_counter() - started
    geometry = fit_ribbon(
        evidence.corners,
        evidence.sides,
        evidence.traces,
        photo.shape[:2],
        strips=strips,
        max_nfev=max_nfev,
        focal_seeds=focal_seeds,
    )
    _validate_projected_grid(geometry.camera)
    geometry_seconds = perf_counter() - started - evidence_seconds
    output_hw = _output_shape(geometry.camera, maximum_output_edge)
    coordinates = geometry.camera.grid(output_hw).astype(np.float32)
    valid = (
        (coordinates[..., 0] >= 0)
        & (coordinates[..., 0] <= photo.shape[1] - 1)
        & (coordinates[..., 1] >= 0)
        & (coordinates[..., 1] <= photo.shape[0] - 1)
    )
    backward = BackwardMap(
        coordinates,
        valid,
        np.ones(output_hw, dtype=np.float32),
        {
            "method": "RGB-only heuristic folded ribbon",
            "source_hw": list(photo.shape[:2]),
            "width_over_height": float(1 / geometry.camera.height),
            "page_extent": "all four detected sides; no text-box cropping or padding",
            "predicted_mask_footprint_coverage": _predicted_footprint_coverage(
                geometry.camera, evidence
            ),
        },
        source_mask=evidence.mask,
    )
    sampled = resample_bilinear_tiled(source, backward)
    # Unsupported sampling is retained in the map used by all later scoring.
    backward = BackwardMap(
        coordinates,
        sampled.valid,
        np.ones(output_hw, dtype=np.float32),
        backward.diagnostics,
        source_mask=evidence.mask,
    )
    illumination, corrected = classical_illumination(sampled.image, sampled.valid)
    diagnostics = {
        "inference_inputs": ["ordinary unmarked RGB photograph"],
        "uses_learned_weights": False,
        "evidence_seconds": evidence_seconds,
        "geometry_seconds": geometry_seconds,
        "total_seconds": perf_counter() - started,
        "output_hw": list(output_hw),
        "valid_fraction": float(sampled.valid.mean()),
        "width_over_height": float(1 / geometry.camera.height),
        "illumination_method": "normalized bright-pixel envelope in encoded RGB",
        "illumination_limit": "dark illustrations and colored paper can bias the estimate",
        "surface_limit": "one family of parallel folds; no general crumple model",
        "resampling": sampled.diagnostics,
    }
    return HeuristicScan(
        evidence,
        geometry,
        backward,
        sampled.image,
        illumination,
        corrected,
        diagnostics,
    )
