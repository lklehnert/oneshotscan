"""Metric 3D regularization and intrinsic flattening, separate from image fitting."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.optimize import least_squares

from oneshotscan.geometry.interpolation import Creases, bending_matrix, fit_grid_values
from oneshotscan.geometry.grid import GridSpec


@dataclass(frozen=True)
class SurfaceFit:
    xyz: NDArray
    measured_rmse: float
    metric_edge_rmse: float
    converged: bool


@dataclass(frozen=True)
class Flattening:
    xy: NDArray
    relative_edge_rmse: float
    max_relative_strain: float
    converged: bool


def refine_material_surface(
    spec: GridSpec,
    measured_xyz: NDArray,
    confidence: NDArray,
    material_size: tuple[float, float],
    *,
    creases: Creases | None = None,
    measurement_sigma: float = 0.001,
    metric_sigma: float = 0.001,
    bending_weight: float = 0.05,
    max_evaluations: int = 200,
) -> SurfaceFit:
    """Refine measured 3D nodes whose material coordinates and scale are known.

    This is suitable for a printed grid plus depth measurements. Projector
    indices alone are not material coordinates. Edge lengths approximate arc
    lengths only when the mesh resolves curvature and fold locations.
    """
    measured_xyz = np.asarray(measured_xyz, dtype=float)
    confidence = np.asarray(confidence, dtype=float)

    if measured_xyz.shape != (spec.count, 3) or confidence.shape != (spec.count,):
        raise ValueError("Metric refinement needs grid-sized 3D measurements")

    if (
        min(material_size) <= 0.0
        or measurement_sigma <= 0.0
        or metric_sigma <= 0.0
        or bending_weight < 0.0
        or max_evaluations < 1
    ):
        raise ValueError("Metric scales and solver limits must be positive")

    initial = fit_grid_values(
        spec,
        measured_xyz,
        confidence,
        smoothing=0.05,
        min_confidence=0.0,
        creases=creases,
        robust_iterations=1,
        huber_delta=measurement_sigma,
    ).values
    observed = confidence > 0.0
    clean = np.where(observed[:, None], measured_xyz, 0.0)
    edges = spec.edges(diagonals=True)
    material_xy = spec.uv() * np.asarray(material_size)
    rest_length = np.linalg.norm(
        material_xy[edges[:, 1]] - material_xy[edges[:, 0]], axis=-1
    )
    bending = bending_matrix(spec, creases)
    square_root_weight = np.sqrt(confidence[observed])[:, None]
    observed_indices = np.flatnonzero(observed)

    def residual(flattened: NDArray) -> NDArray:
        xyz = flattened.reshape(spec.count, 3)
        data = (
            square_root_weight * (xyz[observed] - clean[observed]) / measurement_sigma
        )
        length = np.linalg.norm(xyz[edges[:, 1]] - xyz[edges[:, 0]], axis=-1)
        metric = (length - rest_length) / metric_sigma
        smoothness = np.sqrt(bending_weight) * (bending @ xyz) / metric_sigma
        return np.concatenate((data.ravel(), metric, smoothness.ravel()))

    data_count = 3 * len(observed_indices)
    structure = sparse.lil_matrix(
        (data_count + len(edges) + 3 * bending.shape[0], 3 * spec.count), dtype=int
    )

    for local, node in enumerate(observed_indices):
        for axis in range(3):
            structure[3 * local + axis, 3 * node + axis] = 1

    for local, edge in enumerate(edges):
        for node in edge:
            structure[data_count + local, 3 * node : 3 * node + 3] = 1

    for local in range(bending.shape[0]):
        nodes = bending.indices[bending.indptr[local] : bending.indptr[local + 1]]

        for axis in range(3):
            structure[data_count + len(edges) + 3 * local + axis, 3 * nodes + axis] = 1

    solution = least_squares(
        residual,
        initial.ravel(),
        jac_sparsity=structure.tocsr(),
        loss="soft_l1",
        max_nfev=max_evaluations,
    )
    xyz = solution.x.reshape(spec.count, 3)
    measured_rmse = float(
        np.sqrt(np.mean((xyz[observed] - measured_xyz[observed]) ** 2))
    )
    length = np.linalg.norm(xyz[edges[:, 1]] - xyz[edges[:, 0]], axis=-1)
    edge_rmse = float(np.sqrt(np.mean((length - rest_length) ** 2)))
    return SurfaceFit(xyz, measured_rmse, edge_rmse, bool(solution.success))


def flatten_isometric_grid(
    spec: GridSpec,
    xyz: NDArray,
    *,
    max_evaluations: int = 300,
    maximum_relative_rmse: float = 0.05,
) -> Flattening:
    """Flatten a measured complete grid using intrinsic triangle edge lengths.

    Scale comes from 3D calibration. A pinned first edge fixes planar gauge.
    Occluded texture is not recovered by this operation.
    """
    xyz = np.asarray(xyz, dtype=float)

    if xyz.shape != (spec.count, 3) or not np.isfinite(xyz).all():
        raise ValueError("Intrinsic flattening requires a complete finite 3D grid")

    if max_evaluations < 1 or maximum_relative_rmse <= 0.0:
        raise ValueError("Invalid flattening solver limits")

    triangles = spec.triangles()
    edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
    )
    edges = np.unique(np.sort(edges, axis=-1), axis=0)
    rest_length = np.linalg.norm(xyz[edges[:, 1]] - xyz[edges[:, 0]], axis=-1)

    if np.any(rest_length <= 1e-9):
        raise ValueError("Coincident 3D nodes cannot define a metric mesh")

    grid = xyz.reshape(spec.rows, spec.cols, 3)
    horizontal_length = np.linalg.norm(np.diff(grid, axis=1), axis=-1)
    vertical_length = np.linalg.norm(np.diff(grid, axis=0), axis=-1)
    initial = np.zeros((spec.rows, spec.cols, 2))
    initial[:, 1:, 0] = np.cumsum(horizontal_length, axis=1)
    initial[1:, :, 1] = np.cumsum(vertical_length, axis=0)
    initial = initial.reshape(spec.count, 2)
    first_length = float(np.linalg.norm(xyz[1] - xyz[0]))
    initial[0] = [0.0, 0.0]
    initial[1] = [first_length, 0.0]
    fixed = initial.ravel().copy()
    variable_indices = np.arange(4, 2 * spec.count)
    mean_length = float(np.mean(rest_length))

    def unpack(variables: NDArray) -> NDArray:
        flat = fixed.copy()
        flat[variable_indices] = variables
        return flat.reshape(spec.count, 2)

    def residual(variables: NDArray) -> NDArray:
        xy = unpack(variables)
        length = np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=-1)
        relative_length = (length - rest_length) / rest_length
        points = xy[triangles]
        edge_a = points[:, 1] - points[:, 0]
        edge_b = points[:, 2] - points[:, 0]
        signed_area = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
        fold_penalty = 10.0 * np.minimum(signed_area, 0.0) / mean_length**2
        return np.concatenate((relative_length, fold_penalty))

    structure = sparse.lil_matrix(
        (len(edges) + len(triangles), 2 * spec.count), dtype=int
    )

    for row, pair in enumerate(edges):
        for node in pair:
            structure[row, 2 * node : 2 * node + 2] = 1

    for row, triangle in enumerate(triangles):
        for node in triangle:
            structure[len(edges) + row, 2 * node : 2 * node + 2] = 1

    solution = least_squares(
        residual,
        fixed[variable_indices],
        jac_sparsity=structure.tocsr()[:, variable_indices],
        max_nfev=max_evaluations,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    xy = unpack(solution.x)
    length = np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=-1)
    relative = (length - rest_length) / rest_length
    relative_rmse = float(np.sqrt(np.mean(relative**2)))
    points = xy[triangles]
    edge_a = points[:, 1] - points[:, 0]
    edge_b = points[:, 2] - points[:, 0]
    signed_area = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]

    if np.any(signed_area <= 1e-12):
        raise ValueError("Flattening produced reversed or degenerate triangles")

    if relative_rmse > maximum_relative_rmse:
        raise ValueError(
            f"Mesh is not sufficiently developable: relative edge RMSE {relative_rmse:.4f}"
        )

    return Flattening(
        xy,
        relative_rmse,
        float(np.max(np.abs(relative))),
        bool(solution.success),
    )
