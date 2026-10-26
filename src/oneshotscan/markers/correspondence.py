"""Local observation checks without smoothing coordinates across a paper fold."""

import numpy as np

from oneshotscan.markers.marker_graph import MarkerGraphResult


def grid_observation_support(
    xy: np.ndarray,
    confidence: np.ndarray,
    reference_verified: np.ndarray,
    *,
    maximum_relative_error: float = 0.35,
    min_confidence: float = 0.05,
) -> tuple[np.ndarray, dict]:
    """Require a consistent one-sided extrapolation along each material axis.

    Two adjacent observed neighbors on a ray predict the center independently.
    Either ray along an axis may support it, so a crease need not have equal
    derivatives on both sides. This rejects unsupported correspondences; it
    neither shifts a point nor turns an interpolated point into an observation.
    """
    xy = np.asarray(xy, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    reference_verified = np.asarray(reference_verified, dtype=bool)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 3
        or confidence.shape != xy.shape[:2]
        or reference_verified.shape != xy.shape[:2]
        or not np.isfinite(confidence).all()
        or np.any((confidence < 0) | (confidence > 1))
        or not np.isfinite(maximum_relative_error)
        or not 0 < maximum_relative_error < 0.5
        or not 0 < min_confidence <= 1
    ):
        raise ValueError("Local grid support needs a resolved grid and finite weights")

    observed = (
        reference_verified
        & np.isfinite(xy).all(axis=-1)
        & (confidence >= min_confidence)
    )
    axis_supported = np.zeros((*xy.shape[:2], 2), dtype=bool)
    available_rays = np.zeros(xy.shape[:2], dtype=np.int8)
    consistent_rays = np.zeros_like(available_rays)
    clean = np.where(observed[..., None], xy, 0.0)

    for axis in range(2):
        for direction in (-1, 1):
            near = np.roll(clean, -direction, axis=axis)
            far = np.roll(clean, -2 * direction, axis=axis)
            available = (
                observed
                & np.roll(observed, -direction, axis=axis)
                & np.roll(observed, -2 * direction, axis=axis)
            )
            boundary = [slice(None), slice(None)]
            boundary[axis] = slice(-2, None) if direction > 0 else slice(0, 2)
            available[tuple(boundary)] = False
            step = near - far
            pitch = np.linalg.norm(step, axis=-1)
            residual = np.linalg.norm(clean - (near + step), axis=-1)
            consistent = (
                available
                & (pitch > 1e-8)
                & (residual <= maximum_relative_error * pitch)
            )
            axis_supported[..., axis] |= consistent
            available_rays += available
            consistent_rays += consistent

    supported = observed & axis_supported.all(axis=-1)
    report = {
        "method": "one-sided observed extrapolation on both material axes",
        "maximum_relative_error": maximum_relative_error,
        "observed_reference_nodes": int(observed.sum()),
        "supported_nodes": int(supported.sum()),
        "rejected_nodes": int((observed & ~supported).sum()),
        "nodes_without_two_available_rays": int(
            (observed & (available_rays < 2)).sum()
        ),
        "nodes_with_no_consistent_ray": int((observed & (consistent_rays == 0)).sum()),
        "coordinates_changed": False,
        "reference_created": False,
    }
    return supported, report


def filter_graph_observations(
    graph: MarkerGraphResult,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
) -> MarkerGraphResult:
    """Remove unsupported reference-backed weights without changing point values."""
    supported, report = grid_observation_support(
        graph.dense_xy, graph.dense_confidence, graph.dense_reference_verified
    )
    rejected = graph.dense_reference_verified & ~supported
    confidence = np.where(rejected, 0.0, graph.dense_confidence)
    selection = np.ix_(selected_rows, selected_columns)
    selected_confidence = confidence[selection].reshape(-1)
    selected_verified = graph.dense_reference_verified[selection].reshape(-1)
    selected_assigned = selected_confidence > 0
    dense_assigned = confidence > 0
    diagnostics = {
        **graph.diagnostics,
        "observation_support": {"enabled": True, **report},
        "assigned_dense_markers": int(dense_assigned.sum()),
        "assigned_coarse_markers": int(selected_assigned.sum()),
        "index_reference_verified": bool(
            dense_assigned.any()
            and graph.dense_reference_verified[dense_assigned].all()
        ),
        "reference_verified_assigned_fraction": (
            float(selected_verified[selected_assigned].mean())
            if selected_assigned.any()
            else 0.0
        ),
    }
    return MarkerGraphResult(
        graph.xy.copy(),
        selected_confidence,
        graph.dense_xy.copy(),
        confidence,
        graph.dense_reference_verified.copy(),
        diagnostics,
    )
