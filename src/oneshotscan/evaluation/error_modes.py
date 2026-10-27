"""Annotation-assisted global alignment for geometry diagnosis only."""

import numpy as np


def point_pairs(source, target, *, minimum):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if (
        source.ndim != 2
        or source.shape[1] != 2
        or target.shape != source.shape
        or len(source) < minimum
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Alignment requires finite matched Nx2 points")

    return source, target


def normalize_points(points):
    center = points.mean(axis=0)
    centered = points - center
    radius = np.linalg.norm(centered, axis=1).mean()

    if radius < 1e-12:
        raise ValueError("Alignment points have no spatial extent")

    scale = np.sqrt(2) / radius
    transform = np.array(
        [[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]]
    )
    return centered * scale, transform


def project_points(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or matrix.shape != (3, 3)
        or not np.isfinite(points).all()
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Projection requires finite Nx2 points and a 3x3 matrix")

    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    denominator = homogeneous[:, 2]
    scale = np.linalg.norm(matrix[2]) * np.linalg.norm(
        np.column_stack((points, np.ones(len(points)))), axis=1
    )

    if np.any(np.abs(denominator) <= 1e-12 * np.maximum(scale, 1e-12)):
        raise ValueError("Diagnostic alignment crosses the projective horizon")

    projected = homogeneous[:, :2] / denominator[:, None]

    if not np.isfinite(projected).all():
        raise ValueError("Diagnostic alignment produced nonfinite coordinates")

    return projected


def fit_global_alignment(source, target, mode):
    """Fit a global transform with labels; this cannot be used at inference."""
    minimum = {"translation": 1, "affine": 3, "projective": 4}.get(mode)

    if minimum is None:
        raise ValueError("Unknown global diagnostic alignment")

    source, target = point_pairs(source, target, minimum=minimum)

    if mode == "translation":
        matrix = np.eye(3)
        matrix[:2, 2] = (target - source).mean(axis=0)
        return matrix

    normalized_source, source_transform = normalize_points(source)
    normalized_target, target_transform = normalize_points(target)
    design = np.column_stack((normalized_source, np.ones(len(source))))

    if mode == "affine":
        coefficients, _, rank, _ = np.linalg.lstsq(
            design, normalized_target, rcond=None
        )

        if rank != 3:
            raise ValueError("Affine alignment points are collinear")

        normalized_matrix = np.vstack((coefficients.T, [0, 0, 1]))
    else:
        x, y = normalized_source.T
        u, v = normalized_target.T
        zeros = np.zeros_like(x)
        ones = np.ones_like(x)
        rows_x = np.stack((-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u), axis=1)
        rows_y = np.stack((zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v), axis=1)
        constraints = np.stack((rows_x, rows_y), axis=1).reshape(-1, 9)

        if np.linalg.matrix_rank(constraints) < 8:
            raise ValueError("Projective alignment points are degenerate")

        _, _, vectors = np.linalg.svd(
            constraints, full_matrices=constraints.shape[0] < 9
        )
        normalized_matrix = vectors[-1].reshape(3, 3)

    matrix = np.linalg.solve(target_transform, normalized_matrix @ source_transform)
    matrix /= np.linalg.norm(matrix)
    return matrix


def oracle_error_modes(predicted_grid, reference_grid, *, fit_hw=(13, 9)):
    """Score a dense lattice after fitting transforms on a separate coarse lattice.

    Every transform uses reference labels after prediction. These residuals
    describe representational errors and cannot qualify a scanner checkpoint.
    """
    from oneshotscan.evaluation.photo_geometry import (
        METRIC_HW,
        sample_grid,
        unit_lattice,
    )

    fit_uv = unit_lattice(fit_hw).reshape(-1, 2)
    score_uv = unit_lattice(METRIC_HW).reshape(-1, 2)
    fit_prediction = sample_grid(predicted_grid, fit_uv)
    fit_reference = sample_grid(reference_grid, fit_uv)
    prediction = sample_grid(predicted_grid, score_uv)
    reference = sample_grid(reference_grid, score_uv)
    errors = {"raw": np.linalg.norm(prediction - reference, axis=1)}
    matrices = {}

    for mode in ("translation", "affine", "projective"):
        matrix = fit_global_alignment(fit_prediction, fit_reference, mode)
        aligned = project_points(prediction, matrix)
        errors[mode] = np.linalg.norm(aligned - reference, axis=1)
        matrices[mode] = matrix.tolist()

    planar = fit_global_alignment(fit_uv, fit_reference, "projective")
    errors["reference_planarity"] = np.linalg.norm(
        project_points(score_uv, planar) - reference, axis=1
    )
    return errors, matrices
