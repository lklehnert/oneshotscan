"""Robust integer-label proposals from all geometric grid-edge constraints."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def propose_integer_coordinates(
    coordinates: np.ndarray,
    edges: list[tuple[float, int, int, int, int]],
    *,
    huber_delta: float = 0.25,
    maximum_iterations: int = 32,
) -> tuple[np.ndarray, dict]:
    """Integrate redundant edges before rounding a label-correction proposal.

    This solves a continuous convex Huber problem with one fixed gauge node.
    Rounding need not improve the integer objective. The caller must separately
    require a strict gain in satisfied original-edge weight and recheck absolute
    reference evidence; this helper does not approve or reference any labels.
    """
    coordinates = np.asarray(coordinates)

    if (
        coordinates.ndim != 2
        or coordinates.shape[1:] != (2,)
        or not np.issubdtype(coordinates.dtype, np.signedinteger)
        or len(coordinates) < 2
        or not 0 < huber_delta < 0.5
        or not 1 <= maximum_iterations <= 64
        or not edges
    ):
        raise ValueError("Cycle integration needs integer coordinates and grid edges")

    edge_array = np.asarray(edges, dtype=float)

    if edge_array.ndim != 2 or edge_array.shape[1] != 5:
        raise ValueError("Grid edges require residual, endpoints, axis and step")

    if not np.isfinite(edge_array).all():
        raise ValueError("Invalid geometric grid-edge constraints")

    residual = edge_array[:, 0]
    first, second, axis, step = edge_array[:, 1:].astype(int).T

    if (
        np.any(edge_array[:, 1:] != np.rint(edge_array[:, 1:]))
        or np.any((residual < 0) | (residual >= 1))
        or np.any((first < 0) | (first >= len(coordinates)))
        or np.any((second < 0) | (second >= len(coordinates)))
        or np.any(first == second)
        or np.any((axis < 0) | (axis > 1))
        or np.any((step < 1) | (step > 2))
    ):
        raise ValueError("Invalid geometric grid-edge constraints")

    incidence = sparse.coo_matrix(
        (
            np.tile([-1.0, 1.0], len(edges)),
            (
                np.repeat(np.arange(len(edges)), 2),
                np.stack((first, second), axis=-1).reshape(-1),
            ),
        ),
        shape=(len(edges), len(coordinates)),
    ).tocsr()
    components, _ = sparse.csgraph.connected_components(
        abs(incidence).T @ abs(incidence), directed=False
    )

    if components != 1:
        raise ValueError(
            "Cycle integration must not join disconnected physical islands"
        )

    desired = np.zeros((len(edges), 2))
    desired[np.arange(len(edges)), axis] = step
    initial_error = desired - (coordinates[second] - coordinates[first])
    base_weights = 1.0 - residual
    baseline_satisfied = np.all(initial_error == 0, axis=-1)
    baseline_weight = float(base_weights[baseline_satisfied].sum())
    report = {
        "baseline_geometric_edge_weight": baseline_weight,
        "iterations": 0,
        "converged": True,
        "huber_delta_integer_steps": huber_delta,
    }

    if baseline_satisfied.all():
        return coordinates.copy(), {
            **report,
            "candidate_geometric_edge_weight": baseline_weight,
            "changed_nodes": 0,
        }

    reduced = incidence[:, 1:]
    corrections = np.zeros((len(coordinates) - 1, 2))
    converged = False

    for iteration in range(maximum_iterations):
        error = reduced @ corrections - initial_error
        distance = np.linalg.norm(error, axis=-1)
        weights = base_weights * np.minimum(
            1.0, huber_delta / np.maximum(distance, 1e-12)
        )
        weighted = reduced.multiply(weights[:, None])
        normal = (reduced.T @ weighted).tocsc()
        rhs = weighted.T @ initial_error
        updated = np.asarray(spsolve(normal, rhs))

        if not np.isfinite(updated).all():
            raise ValueError("Cycle integration produced nonfinite corrections")

        converged = bool(np.max(np.abs(updated - corrections)) <= 1e-5)
        corrections = updated

        if converged:
            break

    candidate = coordinates.copy()
    candidate[1:] += np.rint(corrections).astype(coordinates.dtype)
    satisfied = np.all(candidate[second] - candidate[first] == desired, axis=-1)
    return candidate, {
        **report,
        "iterations": iteration + 1,
        "converged": converged,
        "candidate_geometric_edge_weight": float(base_weights[satisfied].sum()),
        "changed_nodes": int(np.any(candidate != coordinates, axis=-1).sum()),
    }
