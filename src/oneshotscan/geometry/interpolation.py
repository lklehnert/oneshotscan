"""Confidence-weighted grid fitting and explicit backward sampling maps."""

from dataclasses import dataclass
import warnings

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from oneshotscan.geometry.grid import GridSpec, Observation


@dataclass(frozen=True)
class Creases:
    horizontal: NDArray
    vertical: NDArray

    @classmethod
    def none(cls, spec: GridSpec) -> "Creases":
        return cls(
            np.zeros((spec.rows, spec.cols - 1), dtype=bool),
            np.zeros((spec.rows - 1, spec.cols), dtype=bool),
        )

    def validate(self, spec: GridSpec) -> None:
        if self.horizontal.shape != (spec.rows, spec.cols - 1):
            raise ValueError("Horizontal crease mask has the wrong shape")

        if self.vertical.shape != (spec.rows - 1, spec.cols):
            raise ValueError("Vertical crease mask has the wrong shape")


@dataclass(frozen=True)
class GridFit:
    values: NDArray
    effective_confidence: NDArray
    residual: NDArray
    imputed: NDArray


@dataclass(frozen=True)
class BackwardMap:
    xy: NDArray
    valid: NDArray
    support: NDArray
    diagnostics: dict
    source_mask: NDArray | None = None

    def __post_init__(self) -> None:
        if self.xy.ndim != 3 or self.xy.shape[-1] != 2:
            raise ValueError("Backward maps must have shape (height, width, 2)")

        if self.valid.shape != self.xy.shape[:2]:
            raise ValueError("Validity shape does not match the map")

        if self.support.shape != self.valid.shape:
            raise ValueError("Support shape does not match validity")

        if not np.isfinite(self.xy[self.valid]).all():
            raise ValueError("Valid map coordinates must be finite")

        if self.source_mask is not None and (
            self.source_mask.ndim != 2 or self.source_mask.dtype != np.bool_
        ):
            raise ValueError("Source support must be a two-dimensional boolean mask")


@dataclass(frozen=True)
class BilinearGridMap:
    """Prepare grid topology once and evaluate global material coordinates in tiles."""

    grid: NDArray
    cell_valid: NDArray
    orientation: float
    diagnostics: dict

    @classmethod
    def prepare(cls, spec: GridSpec, fitted_xy: NDArray):
        values = np.asarray(fitted_xy, dtype=float)

        if values.shape != (spec.count, 2) or not np.isfinite(values).all():
            raise ValueError("A finite, complete fitted grid is required")

        grid = values.reshape(spec.rows, spec.cols, 2)
        valid, orientation = _cell_validity(grid)
        valid, overlap_pairs = _reject_overlapping_cells(grid, valid)
        return cls(
            grid,
            valid,
            orientation,
            {
                "method": "bilinear",
                "invalid_cells": int((~valid).sum()),
                "overlapping_cell_pairs": overlap_pairs,
            },
        )

    def sample(self, v: NDArray, u: NDArray) -> BackwardMap:
        v, u = np.broadcast_arrays(v, u)

        if (
            v.ndim != 2
            or not np.isfinite(v).all()
            or not np.isfinite(u).all()
            or np.any((v < 0) | (v > 1) | (u < 0) | (u > 1))
        ):
            raise ValueError("Map queries must be finite 2D coordinates in [0, 1]")

        row = v * (self.grid.shape[0] - 1)
        column = u * (self.grid.shape[1] - 1)
        cell_row = np.minimum(row.astype(int), self.cell_valid.shape[0] - 1)
        cell_column = np.minimum(column.astype(int), self.cell_valid.shape[1] - 1)
        valid = self.cell_valid[cell_row, cell_column]
        xy = np.stack(
            [
                map_coordinates(self.grid[..., axis], [row, column], order=1)
                for axis in (0, 1)
            ],
            axis=-1,
        )
        return BackwardMap(
            xy.astype(np.float32),
            valid,
            np.ones(valid.shape, dtype=np.float32),
            self.diagnostics,
        )


def bending_matrix(spec: GridSpec, creases: Creases | None = None) -> sparse.csr_matrix:
    creases = Creases.none(spec) if creases is None else creases
    creases.validate(spec)
    indices = np.arange(spec.count).reshape(spec.rows, spec.cols)
    entries: list[tuple[list[int], list[float]]] = []

    for row in range(spec.rows):
        for column in range(1, spec.cols - 1):
            if np.any(creases.horizontal[row, column - 1 : column + 1]):
                continue

            entries.append(
                (indices[row, column - 1 : column + 2].tolist(), [1.0, -2.0, 1.0])
            )

    for row in range(1, spec.rows - 1):
        for column in range(spec.cols):
            if np.any(creases.vertical[row - 1 : row + 1, column]):
                continue

            entries.append(
                (indices[row - 1 : row + 2, column].tolist(), [1.0, -2.0, 1.0])
            )

    for row in range(spec.rows - 1):
        for column in range(spec.cols - 1):
            crosses_crease = (
                creases.horizontal[row : row + 2, column].any()
                or creases.vertical[row, column : column + 2].any()
            )

            if crosses_crease:
                continue

            entries.append(
                (
                    [
                        int(indices[row, column]),
                        int(indices[row, column + 1]),
                        int(indices[row + 1, column]),
                        int(indices[row + 1, column + 1]),
                    ],
                    [np.sqrt(2.0), -np.sqrt(2.0), -np.sqrt(2.0), np.sqrt(2.0)],
                )
            )

    matrix = sparse.lil_matrix((len(entries), spec.count), dtype=float)

    for row, (columns, coefficients) in enumerate(entries):
        matrix[row, columns] = coefficients

    return matrix.tocsr()


def fit_grid_values(
    spec: GridSpec,
    values: NDArray,
    confidence: NDArray,
    *,
    smoothing: float = 0.15,
    min_confidence: float = 0.2,
    creases: Creases | None = None,
    robust_iterations: int = 3,
    huber_delta: float = 3.0,
) -> GridFit:
    """Fit coordinates in their supplied units, without inventing observations.

    Confidence supplies heuristic data weights, not inverse measurement variance.
    Imputed nodes retain zero effective observation confidence.
    """
    values = np.asarray(values, dtype=float)
    confidence = np.asarray(confidence, dtype=float)

    if values.ndim != 2 or values.shape[0] != spec.count:
        raise ValueError("Values must have shape (grid_count, coordinate_dimension)")

    if confidence.shape != (spec.count,) or not np.isfinite(confidence).all():
        raise ValueError("Confidence must be a finite vector matching the grid")

    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Confidence must lie in [0, 1]")

    if (
        not np.isfinite(smoothing)
        or smoothing < 0.0
        or not 0.0 <= min_confidence <= 1.0
        or robust_iterations < 1
        or not np.isfinite(huber_delta)
        or huber_delta <= 0.0
    ):
        raise ValueError("Invalid grid fitting parameters")

    observed = (confidence >= min_confidence) & (confidence > 0.0)

    if not np.isfinite(values[observed]).all():
        raise ValueError("Observed coordinates must be finite")

    nominal = spec.uv()[observed]

    if (
        len(nominal) < 3
        or np.linalg.matrix_rank(np.c_[nominal, np.ones(len(nominal))]) < 3
    ):
        raise ValueError("Fitting requires three noncollinear observed nominal nodes")

    if smoothing == 0.0 and not observed.all():
        raise ValueError("Missing nodes require a nonzero interpolation prior")

    clean = np.where(observed[:, None], values, 0.0)
    base_weights = np.where(observed, confidence, 0.0)
    weights = base_weights.copy()
    bending = bending_matrix(spec, creases)
    regularizer = smoothing * (bending.T @ bending)
    fitted = clean.copy()

    for _ in range(robust_iterations):
        normal = sparse.diags(weights, format="csc") + regularizer
        right_hand_side = weights[:, None] * clean

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                fitted = spsolve(normal.tocsc(), right_hand_side)
                fitted = np.asarray(fitted).reshape(spec.count, values.shape[1])
        except (MatrixRankWarning, RuntimeError) as error:
            raise ValueError(
                "Grid prior is underconstrained; add observations on each crease side"
            ) from error

        if not np.isfinite(fitted).all():
            raise ValueError("Grid fitting produced nonfinite coordinates")

        residual = np.linalg.norm(fitted - clean, axis=-1)
        robust_weight = np.minimum(1.0, huber_delta / np.maximum(residual, 1e-12))
        weights = base_weights * robust_weight

    residual = np.full(spec.count, np.nan)
    residual[observed] = np.linalg.norm(fitted[observed] - values[observed], axis=-1)
    return GridFit(fitted, weights, residual, ~observed)


def fit_observation(observation: Observation, **kwargs) -> GridFit:
    if not observation.index_verified:
        raise ValueError("Index assignment needs independent reference anchors")

    return fit_grid_values(
        observation.spec, observation.xy, observation.confidence, **kwargs
    )


def _cell_validity(xy_grid: NDArray) -> tuple[NDArray, float]:
    corners = np.stack(
        (
            xy_grid[:-1, :-1],
            xy_grid[:-1, 1:],
            xy_grid[1:, 1:],
            xy_grid[1:, :-1],
        ),
        axis=-2,
    )
    edges = np.roll(corners, -1, axis=-2) - corners
    following = np.roll(edges, -1, axis=-2)
    cross = edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]
    finite = np.isfinite(cross).all(axis=-1)
    orientation = float(np.sign(np.nanmedian(cross)))

    if not np.isfinite(orientation) or orientation == 0.0:
        orientation = 1.0

    convex = finite & np.all(cross * orientation > 1e-8, axis=-1)
    return convex, orientation


def _reject_overlapping_cells(grid: NDArray, valid: NDArray) -> tuple[NDArray, int]:
    corners = np.stack(
        (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]),
        axis=-2,
    ).reshape(-1, 4, 2)
    candidates = np.flatnonzero(valid.ravel())
    minimum = corners.min(axis=1)
    maximum = corners.max(axis=1)
    rejected = np.zeros(len(corners), dtype=bool)
    overlap_pairs = 0

    for position, first in enumerate(candidates):
        remaining = candidates[position + 1 :]
        overlap_extent = np.minimum(maximum[first], maximum[remaining]) - np.maximum(
            minimum[first], minimum[remaining]
        )
        possible = remaining[np.all(overlap_extent > 1e-6, axis=-1)]

        for second in possible:
            overlap_area, _ = cv2.intersectConvexConvex(
                corners[first].astype(np.float32),
                corners[second].astype(np.float32),
            )

            if overlap_area > 1e-3:
                rejected[first] = True
                rejected[second] = True
                overlap_pairs += 1

    return valid & ~rejected.reshape(valid.shape), overlap_pairs


def _transform_points(matrix: NDArray, xy: NDArray) -> NDArray:
    homogeneous = np.concatenate((xy, np.ones((*xy.shape[:-1], 1))), axis=-1)
    transformed = homogeneous @ matrix.T
    denominator = transformed[..., 2:3]
    return transformed[..., :2] / np.where(
        abs(denominator) > 1e-12, denominator, np.nan
    )


def _cell_homographies(grid: NDArray) -> NDArray:
    rows, cols = grid.shape[:2]
    source = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    matrices = np.empty((rows - 1, cols - 1, 3, 3))

    for row in range(rows - 1):
        for column in range(cols - 1):
            target = np.array(
                [
                    grid[row, column],
                    grid[row, column + 1],
                    grid[row + 1, column + 1],
                    grid[row + 1, column],
                ],
                dtype=np.float32,
            )
            matrices[row, column] = cv2.getPerspectiveTransform(source, target)

    return matrices


def _homography_seams(matrices: NDArray) -> float:
    maximum_error = 0.0
    fraction = np.linspace(0.0, 1.0, 17)

    for row in range(matrices.shape[0]):
        for column in range(matrices.shape[1]):
            current = matrices[row, column]

            if column + 1 < matrices.shape[1]:
                left = _transform_points(
                    current, np.c_[np.ones_like(fraction), fraction]
                )
                right = _transform_points(
                    matrices[row, column + 1], np.c_[np.zeros_like(fraction), fraction]
                )
                maximum_error = max(
                    maximum_error, float(np.max(np.linalg.norm(left - right, axis=-1)))
                )

            if row + 1 < matrices.shape[0]:
                top = _transform_points(
                    current, np.c_[fraction, np.ones_like(fraction)]
                )
                bottom = _transform_points(
                    matrices[row + 1, column], np.c_[fraction, np.zeros_like(fraction)]
                )
                maximum_error = max(
                    maximum_error, float(np.max(np.linalg.norm(top - bottom, axis=-1)))
                )

    return maximum_error


def dense_backward_map(
    spec: GridSpec,
    fitted_xy: NDArray,
    output_hw: tuple[int, int],
    *,
    method: str = "bilinear",
    confidence: NDArray | None = None,
    seam_tolerance_px: float = 0.25,
) -> BackwardMap:
    fitted_xy = np.asarray(fitted_xy, dtype=float)

    if fitted_xy.shape != (spec.count, 2) or not np.isfinite(fitted_xy).all():
        raise ValueError("A finite, complete fitted grid is required")

    if min(output_hw) < 2:
        raise ValueError("Output dimensions must be at least two pixels")

    if method not in {"bilinear", "tps", "cell-homography"}:
        raise ValueError("Unknown geometric interpolation method")

    grid = fitted_xy.reshape(spec.rows, spec.cols, 2)
    row, column = np.meshgrid(
        np.linspace(0.0, spec.rows - 1, output_hw[0]),
        np.linspace(0.0, spec.cols - 1, output_hw[1]),
        indexing="ij",
    )
    cell_row = np.minimum(row.astype(int), spec.rows - 2)
    cell_column = np.minimum(column.astype(int), spec.cols - 2)
    cell_valid, orientation = _cell_validity(grid)
    cell_valid, overlap_pairs = _reject_overlapping_cells(grid, cell_valid)
    valid = cell_valid[cell_row, cell_column]
    diagnostics = {"method": method, "invalid_cells": int((~cell_valid).sum())}

    diagnostics["overlapping_cell_pairs"] = overlap_pairs

    if method == "bilinear":
        xy = np.stack(
            [
                map_coordinates(grid[..., axis], [row, column], order=1)
                for axis in range(2)
            ],
            axis=-1,
        )
    elif method == "tps":
        interpolator = RBFInterpolator(spec.uv(), fitted_xy, kernel="thin_plate_spline")
        nominal = np.stack((column / (spec.cols - 1), row / (spec.rows - 1)), axis=-1)
        xy = interpolator(nominal.reshape(-1, 2)).reshape(*output_hw, 2)
        derivative_y, derivative_x = np.gradient(xy, axis=(0, 1))
        determinant = (
            derivative_x[..., 0] * derivative_y[..., 1]
            - derivative_x[..., 1] * derivative_y[..., 0]
        )
        valid &= determinant * orientation > 1e-10
    else:
        if seam_tolerance_px < 0.0:
            raise ValueError("Seam tolerance cannot be negative")

        matrices = _cell_homographies(grid)
        seam_error = _homography_seams(matrices)
        diagnostics["max_shared_edge_mismatch_px"] = seam_error

        if not np.isfinite(seam_error) or seam_error > seam_tolerance_px:
            raise ValueError(
                f"Independent cell homographies have {seam_error:.3f}px shared-edge "
                "mismatch; use bilinear or TPS interpolation"
            )

        local_xy = np.stack((column - cell_column, row - cell_row), axis=-1)
        homogeneous = np.concatenate((local_xy, np.ones((*output_hw, 1))), axis=-1)
        transformed = np.einsum(
            "...ij,...j->...i", matrices[cell_row, cell_column], homogeneous
        )
        denominator = transformed[..., 2:3]
        xy = transformed[..., :2] / np.where(
            abs(denominator) > 1e-12, denominator, np.nan
        )
        valid &= np.isfinite(xy).all(axis=-1)

    confidence = np.ones(spec.count) if confidence is None else np.asarray(confidence)

    if confidence.shape != (spec.count,) or not np.isfinite(confidence).all():
        raise ValueError("Support confidence must be a finite grid-sized vector")

    support = map_coordinates(
        confidence.reshape(spec.rows, spec.cols), [row, column], order=1
    )
    return BackwardMap(
        xy.astype(np.float32), valid, support.astype(np.float32), diagnostics
    )


def four_corner_map(corners_xy: NDArray, output_hw: tuple[int, int]) -> BackwardMap:
    corners_xy = np.asarray(corners_xy, dtype=float)

    if corners_xy.shape != (4, 2) or not np.isfinite(corners_xy).all():
        raise ValueError(
            "Corners must be finite top-left, top-right, bottom-right, bottom-left"
        )

    spec = GridSpec(2, 2)
    row_major = corners_xy[[0, 1, 3, 2]]
    valid, _ = _cell_validity(row_major.reshape(2, 2, 2))

    if not valid.all():
        raise ValueError("Four reference corners form a degenerate or crossed polygon")

    return dense_backward_map(spec, row_major, output_hw, method="cell-homography")


def mesh_backward_map(
    flat_xy: NDArray,
    image_xy: NDArray,
    triangles: NDArray,
    output_hw: tuple[int, int],
) -> BackwardMap:
    """Rasterize a flattened irregular mesh as a continuous piecewise-affine map."""
    flat_xy = np.asarray(flat_xy, dtype=float)
    image_xy = np.asarray(image_xy, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)

    if flat_xy.shape != image_xy.shape or flat_xy.ndim != 2 or flat_xy.shape[1] != 2:
        raise ValueError("Flat and image vertices must have matching (N, 2) shapes")

    if not np.isfinite(flat_xy).all() or not np.isfinite(image_xy).all():
        raise ValueError("Mesh backward mapping requires finite vertices")

    if min(output_hw) < 2 or triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("Invalid triangles or output shape")

    extent = np.ptp(flat_xy, axis=0)

    if np.any(extent <= 1e-12):
        raise ValueError("Flattened mesh has degenerate bounds")

    height, width = output_hw
    target_xy = (flat_xy - flat_xy.min(axis=0)) / extent * [width - 1, height - 1]
    xy = np.full((height, width, 2), np.nan, dtype=np.float32)
    valid = np.zeros((height, width), dtype=bool)
    ambiguous = np.zeros((height, width), dtype=bool)

    for face in triangles:
        points = target_xy[face]
        minimum = np.maximum(np.ceil(points.min(axis=0)).astype(int), 0)
        maximum = np.minimum(
            np.floor(points.max(axis=0)).astype(int), [width - 1, height - 1]
        )

        if np.any(maximum < minimum):
            continue

        basis = np.column_stack((points[1] - points[0], points[2] - points[0]))

        if abs(np.linalg.det(basis)) < 1e-12:
            continue

        x, y = np.meshgrid(
            np.arange(minimum[0], maximum[0] + 1),
            np.arange(minimum[1], maximum[1] + 1),
        )
        local = np.stack((x, y), axis=-1) - points[0]
        barycentric = local @ np.linalg.inv(basis).T
        weights = np.concatenate(
            (1.0 - barycentric.sum(axis=-1, keepdims=True), barycentric), axis=-1
        )
        inside = np.all(weights >= -1e-7, axis=-1)
        candidate = weights @ image_xy[face]
        region = np.s_[minimum[1] : maximum[1] + 1, minimum[0] : maximum[0] + 1]
        disagreement = np.linalg.norm(np.nan_to_num(xy[region]) - candidate, axis=-1)
        ambiguous[region] |= inside & valid[region] & (disagreement > 1e-3)
        xy[region][inside] = candidate[inside]
        valid[region] |= inside

    valid &= ~ambiguous
    diagnostics = {
        "method": "flattened-mesh-affine",
        "ambiguous_pixels": int(ambiguous.sum()),
        "metric_bounds": [flat_xy.min(axis=0).tolist(), flat_xy.max(axis=0).tolist()],
    }
    return BackwardMap(xy, valid, valid.astype(np.float32), diagnostics)
