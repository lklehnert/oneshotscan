"""Classical reconstruction and diagnostics for nonlocal planar distances."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class DistanceEmbedding:
    points: np.ndarray
    eigenvalues: np.ndarray
    negative_spectral_fraction: float
    discarded_positive_fraction: float
    initial_stress: float
    final_stress: float
    refinement_iterations: int


def squared_distances(points):
    points = np.asarray(points, dtype=float)

    if points.ndim != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Distances require a finite matrix of point coordinates")

    delta = points[:, None] - points[None, :]
    return np.sum(delta**2, axis=-1)


def checked_distance_matrix(distances):
    distances = np.asarray(distances, dtype=float)

    if (
        distances.ndim != 2
        or distances.shape[0] != distances.shape[1]
        or len(distances) < 4
        or not np.isfinite(distances).all()
        or (distances < -1e-10).any()
        or not np.allclose(distances, distances.T, atol=1e-9, rtol=1e-8)
        or not np.allclose(np.diag(distances), 0, atol=1e-9)
    ):
        raise ValueError("A symmetric, nonnegative squared-distance matrix is required")

    return np.maximum(distances, 0)


def distance_stress(points, distances, weights):
    actual = np.sqrt(np.maximum(squared_distances(points), 0))
    expected = np.sqrt(distances)
    numerator = np.sum(weights * (actual - expected) ** 2)
    denominator = max(float(np.sum(weights * expected**2)), 1e-12)
    return float(np.sqrt(numerator / denominator))


def reconstruct_distances(distances, *, weights=None, refinement_steps=0):
    distances = checked_distance_matrix(distances)
    count = len(distances)

    if type(refinement_steps) is not int or not 0 <= refinement_steps <= 1000:
        raise ValueError("Stress refinement needs an integer step count in 0..1000")

    if weights is None:
        weights = np.ones_like(distances) - np.eye(count)
    else:
        weights = np.asarray(weights, dtype=float).copy()

        if (
            weights.shape != distances.shape
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or not np.allclose(weights, weights.T, atol=1e-9, rtol=1e-8)
        ):
            raise ValueError(
                "Distance weights must be finite, symmetric and nonnegative"
            )

        np.fill_diagonal(weights, 0)

    if connected_components(weights > 0, directed=False, return_labels=False) != 1:
        raise ValueError("The positive-weight distance graph must be connected")

    row_mean = distances.mean(axis=1, keepdims=True)
    gram = -0.5 * (distances - row_mean - row_mean.T + distances.mean())
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    positive = np.maximum(eigenvalues, 0)

    if positive[0] <= 1e-12:
        raise ValueError("The distance matrix describes a collapsed embedding")

    points = eigenvectors[:, :2] * np.sqrt(positive[:2])
    negative_fraction = float(
        np.maximum(-eigenvalues, 0).sum() / max(np.abs(eigenvalues).sum(), 1e-12)
    )
    discarded_fraction = float(positive[2:].sum() / max(positive.sum(), 1e-12))
    initial_stress = distance_stress(points, distances, weights)
    previous_stress = initial_stress
    completed = 0

    if refinement_steps:
        laplacian = np.diag(weights.sum(axis=1)) - weights
        inverse = np.linalg.inv(laplacian + np.ones_like(weights) / count)
        expected = np.sqrt(distances)

        for step in range(refinement_steps):
            actual = np.sqrt(np.maximum(squared_distances(points), 1e-20))
            majorizer = -weights * expected / actual
            np.fill_diagonal(majorizer, 0)
            np.fill_diagonal(majorizer, -majorizer.sum(axis=1))
            candidate = inverse @ majorizer @ points
            candidate -= candidate.mean(axis=0)
            stress = distance_stress(candidate, distances, weights)

            if stress > previous_stress + 1e-10:
                break

            points = candidate
            completed = step + 1

            if previous_stress - stress < 1e-10:
                previous_stress = stress
                break

            previous_stress = stress

    return DistanceEmbedding(
        points,
        eigenvalues,
        negative_fraction,
        discarded_fraction,
        initial_stress,
        distance_stress(points, distances, weights),
        completed,
    )


def align_rigid(points, reference):
    """Resolve translation and reflection/rotation; do not fit a scale factor."""
    points = np.asarray(points, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if (
        points.shape != reference.shape
        or points.ndim != 2
        or points.shape[1] != 2
        or not np.isfinite(points).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Rigid alignment requires matching finite planar point sets")

    centered = points - points.mean(axis=0)
    target = reference - reference.mean(axis=0)
    left, _, right = np.linalg.svd(centered.T @ target)
    return centered @ (left @ right) + reference.mean(axis=0)


def rectangle_chart(points, corner_indices=(0, 1, 2, 3)):
    points = np.asarray(points, dtype=float)
    indices = np.asarray(corner_indices)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not np.isfinite(points).all()
        or indices.shape != (4,)
        or not np.issubdtype(indices.dtype, np.integer)
        or len(set(indices.tolist())) != 4
        or (indices < 0).any()
        or (indices >= len(points)).any()
    ):
        raise ValueError("A rectangle chart requires four distinct embedded corners")

    corners = points[indices]
    across = ((corners[1] - corners[0]) + (corners[2] - corners[3])) / 2
    down = ((corners[3] - corners[0]) + (corners[2] - corners[1])) / 2
    left, _, right = np.linalg.svd(np.column_stack((across, down)))
    basis = left @ right
    width = float(across @ basis[:, 0])
    height = float(down @ basis[:, 1])

    if min(width, height) <= 1e-8:
        raise ValueError("The embedded page rectangle is degenerate")

    centered = (points - corners.mean(axis=0)) @ basis
    material_uv = centered / [width, height] + 0.5
    expected = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    corner_residual = float(np.sqrt(np.mean((material_uv[indices] - expected) ** 2)))
    return material_uv, width / height, corner_residual
