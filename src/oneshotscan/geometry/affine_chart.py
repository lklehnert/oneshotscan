"""Integrate relative affine observations into a classical paper chart.

For two instances of the same printed shape, A maps source displacements at
first_xy to source displacements at second_xy. A consistent photo-to-paper
chart F therefore satisfies DF(second_xy) A = DF(first_xy). The unknowns here
are one continuous bilinear chart, not independently integrated Jacobians.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr


@dataclass(frozen=True)
class AffineRelation:
    first_xy: np.ndarray
    second_xy: np.ndarray
    second_from_first: np.ndarray
    confidence: float = 1.0


@dataclass(frozen=True)
class AffineChart:
    field: np.ndarray
    domain: np.ndarray
    corners: np.ndarray
    diagnostics: dict


def chart_nodes(domain, grid_hw):
    domain = np.asarray(domain, dtype=float)

    if (
        domain.shape != (2, 2)
        or not np.isfinite(domain).all()
        or not (domain[1] > domain[0]).all()
        or len(grid_hw) != 2
        or any(type(size) is not int or not 3 <= size <= 129 for size in grid_hw)
    ):
        raise ValueError("A chart needs finite increasing bounds and a 3..129 grid")

    y, x = np.meshgrid(
        np.linspace(domain[0, 1], domain[1, 1], grid_hw[0]),
        np.linspace(domain[0, 0], domain[1, 0], grid_hw[1]),
        indexing="ij",
    )
    return np.stack((x, y), axis=-1)


def chart_operators(points_xy, domain, grid_hw):
    """Return value and derivative operators; derivatives use unit-domain axes."""
    chart_nodes(domain, grid_hw)
    points = np.asarray(points_xy, dtype=float)
    domain = np.asarray(domain, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Chart queries need finite source-coordinate pairs")

    unit = (points - domain[0]) / (domain[1] - domain[0])

    if (unit < -1e-8).any() or (unit > 1 + 1e-8).any():
        raise ValueError("A chart query lies outside its source domain")

    rows, columns = grid_hw
    lattice = np.clip(unit, 0, 1) * np.array([columns - 1, rows - 1])
    cell = np.floor(lattice).astype(int)
    cell = np.minimum(cell, np.array([columns - 2, rows - 2]))
    x, y = (lattice - cell).T
    base = cell[:, 1] * columns + cell[:, 0]
    indices = base[:, None] + np.array([0, 1, columns, columns + 1])
    values = np.column_stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y))
    dx = np.column_stack((y - 1, 1 - y, -y, y)) * (columns - 1)
    dy = np.column_stack((x - 1, -x, 1 - x, x)) * (rows - 1)
    row_indices = np.repeat(np.arange(len(points)), 4)
    shape = (len(points), rows * columns)
    operators = []

    for coefficients in (values, dx, dy):
        operators.append(
            sparse.csr_matrix(
                (coefficients.ravel(), (row_indices, indices.ravel())), shape=shape
            )
        )

    return tuple(operators)


def sample_chart(field, points_xy, domain):
    field = np.asarray(field, dtype=float)

    if field.ndim != 3 or field.shape[2] != 2 or not np.isfinite(field).all():
        raise ValueError("A chart field needs two finite material coordinates")

    values, dx, dy = chart_operators(points_xy, domain, field.shape[:2])
    nodes = field.reshape(-1, 2)
    jacobians = np.stack((dx @ nodes, dy @ nodes), axis=-1)
    return values @ nodes, jacobians


def projective_field(corners, domain, grid_hw):
    corners = np.asarray(corners, dtype=float)
    target = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)

    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Four finite ordered source corners are required")

    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), target)

    if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) < 1e-14:
        raise ValueError("The source corners do not define an invertible chart")

    nodes = chart_nodes(domain, grid_hw)
    field = cv2.perspectiveTransform(nodes.reshape(1, -1, 2), homography)
    return field.reshape(*grid_hw, 2), homography


def relation_operator(relations, domain, grid_hw):
    """Encode DF(second) A - DF(first), accounting for source-axis scales."""
    node_count = int(np.prod(grid_hw))

    if not relations:
        return sparse.csr_matrix((0, node_count)), np.empty(0)

    first = np.asarray([relation.first_xy for relation in relations], dtype=float)
    second = np.asarray([relation.second_xy for relation in relations], dtype=float)
    affine = np.asarray(
        [relation.second_from_first for relation in relations], dtype=float
    )
    confidence = np.asarray([relation.confidence for relation in relations])

    if (
        affine.shape != (len(relations), 2, 2)
        or not np.isfinite(affine).all()
        or not np.isfinite(confidence).all()
        or (confidence <= 0).any()
        or (confidence > 1).any()
        or (np.linalg.det(affine) <= 1e-8).any()
    ):
        raise ValueError("Relative affine observations need positive finite support")

    span = np.asarray(domain, dtype=float)[1] - np.asarray(domain, dtype=float)[0]
    affine = affine * span[None, None, :] / span[None, :, None]
    _, first_dx, first_dy = chart_operators(first, domain, grid_hw)
    _, second_dx, second_dy = chart_operators(second, domain, grid_hw)
    columns = []

    for axis, first_derivative in enumerate((first_dx, first_dy)):
        columns.append(
            second_dx.multiply(affine[:, 0, axis, None])
            + second_dy.multiply(affine[:, 1, axis, None])
            - first_derivative
        )

    return sparse.vstack(columns).tocsr(), np.tile(confidence, 2)


def curvature_operator(grid_hw):
    rows, columns = grid_hw
    across = (
        sparse.diags(
            [np.ones(columns - 2), -2 * np.ones(columns - 2), np.ones(columns - 2)],
            [0, 1, 2],
            shape=(columns - 2, columns),
        )
        * (columns - 1) ** 2
    )
    down = (
        sparse.diags(
            [np.ones(rows - 2), -2 * np.ones(rows - 2), np.ones(rows - 2)],
            [0, 1, 2],
            shape=(rows - 2, rows),
        )
        * (rows - 1) ** 2
    )
    return sparse.vstack(
        (sparse.kron(sparse.eye(rows), across), sparse.kron(down, sparse.eye(columns)))
    ).tocsr()


def _solve_field(
    boundary, axes, targets, prior, curvature, relation, weights, settings
):
    node_count = len(prior)
    fields = []

    for axis in (0, 1):
        selected = axes == axis
        boundary_scale = np.sqrt(settings["boundary_weight"] / selected.sum())
        prior_scale = np.sqrt(settings["prior_weight"] / node_count)
        smooth_scale = np.sqrt(settings["smoothness_weight"] / curvature.shape[0])
        blocks = [
            boundary[selected] * boundary_scale,
            sparse.eye(node_count, format="csr") * prior_scale,
            curvature * smooth_scale,
        ]
        right = [
            targets[selected] * boundary_scale,
            prior[:, axis] * prior_scale,
            (curvature @ prior[:, axis]) * smooth_scale,
        ]

        if relation.shape[0]:
            scale = np.sqrt(settings["relation_weight"] * weights / len(weights))
            blocks.append(relation.multiply(scale[:, None]))
            right.append(np.zeros(len(weights)))

        solved = lsmr(
            sparse.vstack(blocks).tocsr(),
            np.concatenate(right),
            atol=1e-10,
            btol=1e-10,
            maxiter=5000,
        )

        if not np.isfinite(solved[0]).all() or solved[1] not in (0, 1, 2):
            raise ValueError("The affine chart least-squares solve did not converge")

        fields.append(solved[0])

    return np.column_stack(fields)


def solve_affine_chart(
    corners,
    boundary_xy,
    boundary_axes,
    boundary_values,
    relations=(),
    *,
    domain=None,
    grid_hw=(25, 19),
    boundary_weight=100.0,
    relation_weight=1.0,
    prior_weight=0.02,
    smoothness_weight=0.0005,
    robust_steps=4,
    validation_xy=None,
):
    """Fit one chart, constraining only each boundary's known material axis."""
    corners = np.asarray(corners, dtype=float)
    boundary_xy = np.asarray(boundary_xy, dtype=float)
    axes = np.asarray(boundary_axes)
    targets = np.asarray(boundary_values, dtype=float)
    settings = {
        "boundary_weight": boundary_weight,
        "relation_weight": relation_weight,
        "prior_weight": prior_weight,
        "smoothness_weight": smoothness_weight,
    }

    if (
        boundary_xy.ndim != 2
        or boundary_xy.shape[1] != 2
        or axes.shape != (len(boundary_xy),)
        or targets.shape != axes.shape
        or not np.isfinite(targets).all()
        or not np.isin(axes, [0, 1]).all()
        or not all((axes == axis).any() for axis in (0, 1))
        or not np.isfinite(list(settings.values())).all()
        or any(value <= 0 for value in settings.values())
        or type(robust_steps) is not int
        or not 1 <= robust_steps <= 20
    ):
        raise ValueError("Affine chart observations or regularization are invalid")

    if domain is None:
        lower = boundary_xy.min(axis=0)
        upper = boundary_xy.max(axis=0)
        margin = 0.04 * (upper - lower)
        domain = np.stack((lower - margin, upper + margin))

    domain = np.asarray(domain, dtype=float)
    prior, homography = projective_field(corners, domain, grid_hw)
    boundary, _, _ = chart_operators(boundary_xy, domain, grid_hw)
    relation, confidence = relation_operator(relations, domain, grid_hw)
    curvature = curvature_operator(grid_hw)
    prior = prior.reshape(-1, 2)
    baseline_settings = {**settings, "relation_weight": 0.0}
    baseline = _solve_field(
        boundary,
        axes,
        targets,
        prior,
        curvature,
        relation,
        np.zeros_like(confidence),
        baseline_settings,
    )
    fitted = baseline.copy()
    weights = confidence.copy()

    for _ in range(robust_steps if len(relations) else 0):
        fitted = _solve_field(
            boundary, axes, targets, prior, curvature, relation, weights, settings
        )
        residual = np.linalg.norm(relation @ fitted, axis=1)
        threshold = max(0.02, 1.4826 * float(np.median(residual)))
        weights = confidence * np.minimum(1.0, threshold / np.maximum(residual, 1e-12))

    if validation_xy is None:
        unit = chart_nodes([[0, 0], [1, 1]], (33, 25)).reshape(1, -1, 2)
        validation_xy = cv2.perspectiveTransform(unit, np.linalg.inv(homography))[0]

    validation_xy = np.asarray(validation_xy, dtype=float)
    baseline_field = baseline.reshape(*grid_hw, 2)
    _, base_jacobian = sample_chart(baseline_field, validation_xy, domain)
    determinants = np.linalg.det(base_jacobian)
    orientation = np.sign(np.median(determinants))

    if orientation == 0 or (orientation * determinants <= 1e-6).any():
        raise ValueError("The boundary-only chart contains a local foldover")

    fraction = 1.0

    for _ in range(18):
        field = (baseline + fraction * (fitted - baseline)).reshape(*grid_hw, 2)
        _, jacobians = sample_chart(field, validation_xy, domain)

        if (orientation * np.linalg.det(jacobians) > 1e-6).all():
            break

        fraction *= 0.5
    else:
        fraction = 0.0
        field = baseline_field

    boundary_prediction = boundary @ field.reshape(-1, 2)
    boundary_residual = boundary_prediction[np.arange(len(axes)), axes] - targets
    relation_before = np.linalg.norm(relation @ baseline, axis=1)
    relation_after = np.linalg.norm(relation @ field.reshape(-1, 2), axis=1)
    diagnostics = {
        "relative_affine_observations": len(relations),
        "accepted_update_fraction": fraction,
        "boundary_axis_residual_max": float(np.abs(boundary_residual).max()),
        "relation_residual_median_before": (
            float(np.median(relation_before)) if len(relations) else None
        ),
        "relation_residual_median_after": (
            float(np.median(relation_after)) if len(relations) else None
        ),
        "orientation": int(orientation),
        "source_coordinate_frame": "native source-photo pixels",
        "derivative_coordinate_frame": "unit source-domain axes",
        "settings": settings,
    }
    return AffineChart(field, domain, corners, diagnostics)


def invert_affine_chart(chart, output_hw=(89, 61)):
    target = chart_nodes([[0, 0], [1, 1]], output_hw).reshape(-1, 2)
    _, homography = projective_field(chart.corners, chart.domain, chart.field.shape[:2])
    points = cv2.perspectiveTransform(target[None], np.linalg.inv(homography))[0]
    span = chart.domain[1] - chart.domain[0]

    for _ in range(50):
        values, jacobians = sample_chart(chart.field, points, chart.domain)
        residual = values - target
        errors = np.linalg.norm(residual, axis=1)

        if errors.max() < 1e-7:
            break

        if (np.abs(np.linalg.det(jacobians)) < 1e-10).any():
            raise ValueError("The inverse chart encountered a singular local map")

        delta = np.linalg.solve(jacobians, residual[..., None])[..., 0]
        lengths = np.linalg.norm(delta, axis=1)
        delta *= np.minimum(1.0, 0.15 / np.maximum(lengths, 1e-12))[:, None]
        accepted = np.zeros(len(points), dtype=bool)
        scales = np.ones(len(points))

        for _ in range(12):
            trial = np.clip(points - scales[:, None] * delta * span, *chart.domain)
            trial_values, _ = sample_chart(chart.field, trial, chart.domain)
            improved = np.linalg.norm(trial_values - target, axis=1) <= errors
            update = ~accepted & improved
            points[update] = trial[update]
            accepted |= improved

            if accepted.all():
                break

            scales[~accepted] *= 0.5

    values, _ = sample_chart(chart.field, points, chart.domain)
    maximum = float(np.linalg.norm(values - target, axis=1).max())

    if maximum > 1e-4:
        raise ValueError("The complete material domain could not be inverted")

    return points.reshape(*output_hw, 2), {"inverse_material_residual_max": maximum}
