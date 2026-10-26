"""Separate material-coordinate and calibrated structured-light restoration paths."""

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.geometry.camera import Camera, triangulate
from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.geometry.interpolation import (
    BackwardMap,
    Creases,
    dense_backward_map,
    fit_observation,
    mesh_backward_map,
)
from oneshotscan.geometry.grid import Observation
from oneshotscan.geometry.resample import Resampled, resample
from oneshotscan.geometry.surface import flatten_isometric_grid


@dataclass(frozen=True)
class Restoration:
    result: Resampled
    backward: BackwardMap
    fitted_xy: np.ndarray
    diagnostics: dict


def restore_material(
    source_rgb: np.ndarray,
    observation: Observation,
    output_hw: tuple[int, int],
    *,
    method: str = "bilinear",
    smoothing: float = 0.15,
    min_confidence: float = 0.5,
    creases: Creases | None = None,
    filter_name: str = "bilinear",
) -> Restoration:
    started = time.perf_counter()
    fitted = fit_observation(
        observation,
        smoothing=smoothing,
        min_confidence=min_confidence,
        creases=creases,
    )
    backward = dense_backward_map(
        observation.spec,
        fitted.values,
        output_hw,
        method=method,
        confidence=fitted.effective_confidence,
    )
    fitted_at = time.perf_counter()
    result = resample(source_rgb, backward, filter_name=filter_name)
    completed = time.perf_counter()
    diagnostics = {
        "mode": "material",
        "geometry": "explicit_material_to_image_backward_map",
        "metric_3d_reconstruction": False,
        "index_reference_verified": observation.index_verified,
        "observed_nodes": int((~fitted.imputed).sum()),
        "imputed_nodes": int(fitted.imputed.sum()),
        "crease_prior": "external" if creases is not None else "none",
        "fit_and_map_ms": 1000.0 * (fitted_at - started),
        "resample_ms": 1000.0 * (completed - fitted_at),
        "total_geometry_and_resample_ms": 1000.0 * (completed - started),
        **backward.diagnostics,
        "resampling": result.diagnostics,
        "occluded_texture_recovery": False,
    }
    return Restoration(result, backward, fitted.values, diagnostics)


def restore_projected(
    source_rgb: np.ndarray,
    observation: Observation,
    camera: Camera,
    projector: Camera,
    projector_xy: np.ndarray,
    output_width: int,
    *,
    min_confidence: float = 0.5,
    filter_name: str = "bilinear",
    max_ray_gap: float = 0.005,
) -> Restoration:
    if not observation.index_verified:
        raise ValueError(
            "Projected grid indices need independently identified reference anchors"
        )

    if source_rgb.shape[:2] != camera.image_hw or output_width < 2:
        raise ValueError("Camera dimensions must match the registered RGB source")

    camera_xy = observation.xy.copy()
    camera_xy[observation.confidence < min_confidence] = np.nan
    reconstruction = triangulate(
        camera,
        projector,
        camera_xy,
        projector_xy,
        max_ray_gap=max_ray_gap,
    )

    if not reconstruction.valid.all():
        missing = int((~reconstruction.valid).sum())
        raise ValueError(
            f"{missing} projected nodes lack reliable depth; intrinsic flattening "
            "requires separately validated 3D completion or complete observations"
        )

    flattened = flatten_isometric_grid(observation.spec, reconstruction.xyz)

    if not flattened.converged:
        raise ValueError("Intrinsic flattening did not converge")

    extent = np.ptp(flattened.xy, axis=0)
    output_height = max(2, int(round((output_width - 1) * extent[1] / extent[0])) + 1)
    backward = mesh_backward_map(
        flattened.xy,
        observation.xy,
        observation.spec.triangles(),
        (output_height, output_width),
    )
    result = resample(source_rgb, backward, filter_name=filter_name)
    diagnostics = {
        "mode": "projected",
        "geometry": "calibrated_ray_triangulation_and_intrinsic_flattening",
        "index_reference_verified": True,
        "coverage": "illuminated_grid_patch_only",
        "relative_edge_rmse": flattened.relative_edge_rmse,
        "max_relative_strain": flattened.max_relative_strain,
        "ray_gap_max_calibration_units": float(np.max(reconstruction.ray_gap)),
        "reprojection_max_px": float(np.max(reconstruction.reprojection_px)),
        "resampling": result.diagnostics,
        "occluded_texture_recovery": False,
        **backward.diagnostics,
    }
    return Restoration(result, backward, observation.xy, diagnostics)


def node_overlay(
    image: np.ndarray, xy: np.ndarray, confidence: np.ndarray
) -> np.ndarray:
    overlay = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)

    for index, (point, score) in enumerate(zip(xy, confidence, strict=True)):
        if not np.isfinite(point).all():
            continue

        center = tuple(np.rint(point).astype(int))
        color = (30, 210, 70) if score >= 0.5 else (230, 50, 40)
        cv2.circle(overlay, center, 3, color, 1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            str(index),
            (center[0] + 3, center[1] - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            color,
            1,
            cv2.LINE_AA,
        )

    return overlay.astype(np.float32) / 255.0


def save_restoration(directory: str | Path, restoration: Restoration) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_rgb(directory / "restored.png", restoration.result.image)
    write_rgb(directory / "valid.png", restoration.result.valid.astype(np.float32))
    write_rgb(
        directory / "observation-support.png",
        np.clip(restoration.backward.support, 0, 1),
    )
    source_support = (
        {"source_mask": restoration.backward.source_mask}
        if restoration.backward.source_mask is not None
        else {}
    )
    np.savez_compressed(
        directory / "backward-map.npz",
        xy=restoration.backward.xy,
        valid=restoration.result.valid,
        support=restoration.backward.support,
        fitted_xy=restoration.fitted_xy,
        **source_support,
    )
    write_json(directory / "diagnostics.json", restoration.diagnostics)
