"""Post-inference geometry scoring shared by stage and complete-scanner checks."""

import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.evaluation.photo_geometry_metrics import (
    material_line_metrics,
    summarize_material_lines,
)
from oneshotscan.geometry.resample import bilinear_samples, resample


METRIC_HW = (177, 121)
GRID_HW = (45, 31)
ASPECT_REJECTION_ERROR = 24.0
NORMALIZED_REJECTION_ERROR = float(np.hypot(320, 320))


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)) if len(values) else None,
        "p95": float(np.quantile(values, 0.95)) if len(values) else None,
        "maximum": float(np.max(values)) if len(values) else None,
    }


def unit_lattice(output_hw):
    row, column = np.meshgrid(
        np.linspace(0, 1, output_hw[0]),
        np.linspace(0, 1, output_hw[1]),
        indexing="ij",
    )
    return np.stack((column, row), axis=-1)


def sample_grid(grid, material_uv):
    grid = np.asarray(grid)
    values, inside = bilinear_samples(
        grid, material_uv * (np.asarray(grid.shape[1::-1]) - 1)
    )

    if not inside.all() or not np.isfinite(values).all():
        raise ValueError("Geometry scoring requires finite supported grid samples")

    return values


def score_geometry(result, image, target_mask, annotation_xy, xyz):
    """Use annotation fields only to score an already completed RGB prediction."""
    corners = annotation_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    reference = np.rot90(annotation_xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    ratio = float(width / height)
    source_scale = 320 / np.asarray(image.shape[1::-1])
    nodes = unit_lattice(GRID_HW)
    grid_delta = sample_grid(result["grid"]["xy"], nodes) - sample_grid(
        reference, nodes
    )
    grid_source = np.linalg.norm(grid_delta, axis=-1)
    grid_normalized = np.linalg.norm(grid_delta * source_scale, axis=-1)

    backward = result["restoration"].backward
    material = unit_lattice(METRIC_HW).reshape(-1, 2)
    output_coordinates = material * (np.asarray(backward.valid.shape[::-1]) - 1)
    mapped, inside = bilinear_samples(backward.xy, output_coordinates)
    supported, _ = bilinear_samples(backward.valid.astype(float), output_coordinates)
    expected = sample_grid(reference, material)
    delta = mapped - expected
    dense_source = np.linalg.norm(delta, axis=-1)
    dense_normalized = np.linalg.norm(delta * source_scale, axis=-1)
    missing = ~inside | (supported < 0.999)
    dense_source[missing] = np.hypot(*image.shape[:2])
    dense_normalized[missing] = NORMALIZED_REJECTION_ERROR

    predicted_mask = result["boundary"]["mask"]
    expected_mask = np.asarray(target_mask) >= 0.5
    intersection = int((predicted_mask & expected_mask).sum())
    union = int((predicted_mask | expected_mask).sum())
    replay = resample(image, backward)
    source_exact = bool(
        np.array_equal(replay.image, result["restoration"].result.image)
    )

    if not source_exact:
        raise AssertionError("Original-pixel replay changed the geometric scan")

    record = {
        "status": "ok",
        "predicted_width_over_height": result["aspect"]["width_over_height"],
        "reference_width_over_height": ratio,
        "relative_aspect_error": abs(result["aspect"]["width_over_height"] / ratio - 1),
        "boundary_iou": intersection / max(union, 1),
        "true_page_mask_recall": intersection / max(int(expected_mask.sum()), 1),
        "predicted_page_mask_precision": intersection
        / max(int(predicted_mask.sum()), 1),
        "grid_error_source_px": distribution(grid_source.ravel()),
        "grid_error_320eq_px": distribution(grid_normalized.ravel()),
        "map_error_source_px": distribution(dense_source),
        "map_error_320eq_px": distribution(dense_normalized),
        "map_recall_3_source_px": float((dense_source <= 3).mean()),
        "map_recall_3_320eq_px": float((dense_normalized <= 3).mean()),
        "material_lines": material_line_metrics(backward, reference),
        "output_hw": list(backward.valid.shape),
        "timing_ms": result["diagnostics"]["timing_ms"],
        "source_pixel_replay_exact": source_exact,
        "predicted_page_footprint_coverage": backward.diagnostics[
            "predicted_mask_footprint_coverage"
        ],
    }
    errors = {
        "grid_source": grid_source.ravel(),
        "grid_normalized": grid_normalized.ravel(),
        "dense_source": dense_source,
        "dense_normalized": dense_normalized,
    }
    return record, errors


def rejected_errors(image):
    diagonal = float(np.hypot(*image.shape[:2]))
    return {
        "grid_source": np.full(np.prod(GRID_HW), diagonal),
        "grid_normalized": np.full(np.prod(GRID_HW), NORMALIZED_REJECTION_ERROR),
        "dense_source": np.full(np.prod(METRIC_HW), diagonal),
        "dense_normalized": np.full(np.prod(METRIC_HW), NORMALIZED_REJECTION_ERROR),
    }


def summarize_geometry(records, pooled):
    accepted = [record for record in records if record["status"] == "ok"]
    return {
        "captures": len(records),
        "accepted": len(accepted),
        "rejected": len(records) - len(accepted),
        "grid_error_source_px_all_captures": distribution(pooled["grid_source"]),
        "grid_error_320eq_px_all_captures": distribution(pooled["grid_normalized"]),
        "map_error_source_px_all_captures": distribution(pooled["dense_source"]),
        "map_error_320eq_px_all_captures": distribution(pooled["dense_normalized"]),
        "all_capture_map_recall_3_source_px": float(
            (np.asarray(pooled["dense_source"]) <= 3).mean()
        ),
        "all_capture_map_recall_3_320eq_px": float(
            (np.asarray(pooled["dense_normalized"]) <= 3).mean()
        ),
        "relative_aspect_error_all_captures": distribution(
            [record["relative_aspect_error"] for record in records]
        ),
        "material_lines": summarize_material_lines(records),
        "all_source_replay_exact": bool(accepted)
        and all(record["source_pixel_replay_exact"] for record in accepted),
    }
