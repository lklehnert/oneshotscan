"""Affine-invariant derivative-change targets and covariant-Hessian integration.

For a two-dimensional map g, the six coefficients satisfy H_ij g = Jg Gamma_ij.
An affine change of source coordinates changes J and H together and leaves Gamma
unchanged. These are coefficients of the mapping, not a recovered physical
surface connection. Three source positions fix the otherwise affine gauge.
"""

from dataclasses import dataclass
from functools import lru_cache
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve


@dataclass(frozen=True)
class ConnectionReconstruction:
    mapping: np.ndarray
    residual_rms: float
    anchor_error_max: float


@lru_cache(maxsize=16)
def difference_operators(grid_hw):
    """Return first and second derivatives in unit material coordinates."""
    if (
        len(grid_hw) != 2
        or any(type(size) is not int or not 5 <= size <= 257 for size in grid_hw)
        or np.prod(grid_hw) > 20000
    ):
        raise ValueError("Connection integration needs a bounded grid of at least 5x5")

    rows, columns = grid_hw

    def axis_operators(size):
        first = sparse.lil_matrix((size, size), dtype=float)
        second = sparse.lil_matrix((size, size), dtype=float)

        for index in range(size):
            left = min(max(index - 1, 0), size - 3)
            sites = np.arange(left, left + 3)
            offsets = (sites - index) / (size - 1)
            moments = np.vstack((np.ones(3), offsets, offsets**2))
            first[index, sites] = np.linalg.solve(moments, [0, 1, 0])
            second[index, sites] = np.linalg.solve(moments, [0, 0, 2])

        return first.tocsr(), second.tocsr()

    column_first, column_second = axis_operators(columns)
    row_first, row_second = axis_operators(rows)
    derivative_u = sparse.kron(sparse.eye(rows), column_first, format="csr")
    derivative_v = sparse.kron(row_first, sparse.eye(columns), format="csr")
    second_uu = sparse.kron(sparse.eye(rows), column_second, format="csr")
    second_uv = derivative_v @ derivative_u
    second_vv = sparse.kron(row_second, sparse.eye(columns), format="csr")
    return derivative_u, derivative_v, second_uu, second_uv, second_vv


def connection_targets(mapping, *, maximum_condition=1e8):
    """Compute six Gamma values per node using the integration's exact stencil.

    Degenerate or numerically unsupported Jacobians are rejected. Reflections
    are allowed; orientation is not silently changed to fit a positive prior.
    """
    mapping = np.asarray(mapping, dtype=np.float64)

    if (
        mapping.ndim != 3
        or mapping.shape[-1] != 2
        or not np.isfinite(mapping).all()
        or not np.isfinite(maximum_condition)
        or maximum_condition <= 1
    ):
        raise ValueError("Connection targets need a finite two-component grid")

    operators = difference_operators(mapping.shape[:2])
    flat = mapping.reshape(-1, 2)
    jacobian = np.stack((operators[0] @ flat, operators[1] @ flat), axis=-1)
    condition = np.linalg.cond(jacobian)

    if np.any(condition > maximum_condition):
        raise ValueError("Mapping Jacobians are degenerate or ill-conditioned")

    hessian = np.stack([operator @ flat for operator in operators[2:]], axis=-1)
    coefficients = np.linalg.solve(jacobian, hessian)
    coefficients = coefficients.transpose(0, 2, 1)
    return coefficients.reshape(*mapping.shape[:2], 3, 2)


def connection_operator(coefficients):
    coefficients = np.asarray(coefficients, dtype=np.float64)

    if (
        coefficients.ndim != 4
        or coefficients.shape[-2:] != (3, 2)
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError(
            "A connection must be finite with grid, Hessian and axis indices"
        )

    derivative_u, derivative_v, *hessians = difference_operators(coefficients.shape[:2])
    flat = coefficients.reshape(-1, 3, 2)
    equations = []

    for index, hessian in enumerate(hessians):
        equation = (
            hessian
            - sparse.diags(flat[:, index, 0]) @ derivative_u
            - sparse.diags(flat[:, index, 1]) @ derivative_v
        )
        equations.append(equation)

    # Equalize the three derivative orders by the stencil scale, not by the
    # predicted values. This preserves the declared least-squares objective.
    scale = np.array(
        [
            (coefficients.shape[1] - 1) ** -2,
            1 / ((coefficients.shape[0] - 1) * (coefficients.shape[1] - 1)),
            (coefficients.shape[0] - 1) ** -2,
        ]
    )
    return sparse.vstack(
        [equation * factor for equation, factor in zip(equations, scale)],
        format="csr",
    )


def gauge_indices(grid_hw):
    rows, columns = grid_hw
    difference_operators(tuple(grid_hw))
    return np.array([0, columns - 1, (rows - 1) * columns], dtype=np.int64)


def reconstruct_connection(coefficients, anchors):
    """Solve both source-coordinate components with three exact gauge anchors."""
    coefficients = np.asarray(coefficients, dtype=np.float64)
    anchors = np.asarray(anchors, dtype=np.float64)
    operator = connection_operator(coefficients)

    if anchors.shape != (3, 2) or not np.isfinite(anchors).all():
        raise ValueError("Three finite source-coordinate anchors are required")

    anchor_matrix = np.column_stack((anchors[1] - anchors[0], anchors[2] - anchors[0]))

    if np.linalg.cond(anchor_matrix) > 1e8:
        raise ValueError("The three gauge anchors must be noncollinear")

    indices = gauge_indices(coefficients.shape[:2])
    free = np.ones(operator.shape[1], dtype=bool)
    free[indices] = False
    restricted = operator[:, free]
    right_hand_side = -(operator[:, indices] @ anchors)
    normal = (restricted.T @ restricted).tocsc()

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            solution = spsolve(normal, restricted.T @ right_hand_side)
        except (MatrixRankWarning, RuntimeError) as error:
            raise ValueError("The connection does not define a stable chart") from error

    if not np.isfinite(solution).all():
        raise ValueError("Connection integration produced nonfinite coordinates")

    mapping = np.empty((operator.shape[1], 2), dtype=np.float64)
    mapping[indices] = anchors
    mapping[free] = solution
    residual = operator @ mapping
    return ConnectionReconstruction(
        mapping.reshape(*coefficients.shape[:2], 2),
        float(np.sqrt(np.mean(residual**2))),
        float(np.max(np.abs(mapping[indices] - anchors))),
    )
