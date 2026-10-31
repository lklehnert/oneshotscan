"""Per-page repeated-shape registration and a jointly fitted material chart."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class GlyphPatch:
    center_xy: np.ndarray
    pixel_step: float
    image: np.ndarray
    descriptor: np.ndarray


@dataclass(frozen=True)
class ShapeRelation:
    first: int
    second: int
    first_to_second: np.ndarray
    correlation: float
    cycle_rms: float


def extract_page_shapes(photo, valid=None, *, maximum_shapes=500, patch_size=40):
    source = as_float_image(photo, copy=False)

    if source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("Shape extraction requires an RGB photograph")

    if type(maximum_shapes) is not int or maximum_shapes < 1:
        raise ValueError("A positive shape budget is required")

    if type(patch_size) is not int or patch_size < 16:
        raise ValueError("Registration patches must have at least 16 pixels per side")

    if valid is None:
        valid = np.ones(source.shape[:2], dtype=bool)

    valid = np.asarray(valid, dtype=bool)

    if valid.shape != source.shape[:2]:
        raise ValueError("The support mask must match the photograph")

    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    encoded = np.rint(gray * 255).astype(np.uint8)
    ink = cv2.adaptiveThreshold(
        encoded, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 35, 10,
    )
    ink[~valid] = 0
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(ink)
    candidates = []

    for label in range(1, count):
        left, top, width, height, area = statistics[label]

        if not (
            6 <= height <= min(100, source.shape[0] * 0.08)
            and 2 <= width <= height * 2.2
            and 0.08 <= area / (width * height) <= 0.88
        ):
            continue

        center = np.array([left + (width - 1) / 2, top + (height - 1) / 2])
        extent = max(width, height) * 1.5
        step = extent / (patch_size - 1)
        axis = np.arange(patch_size, dtype=np.float32) - (patch_size - 1) / 2
        map_y, map_x = np.meshgrid(axis, axis, indexing="ij")
        map_x = (center[0] + map_x * step).astype(np.float32)
        map_y = (center[1] + map_y * step).astype(np.float32)
        component = (labels[top:top + height, left:left + width] == label)
        background = float(np.quantile(gray[top:top + height, left:left + width], 0.9))
        isolated = np.where(
            component,
            np.maximum(background - gray[top:top + height, left:left + width], 0),
            0,
        ).astype(np.float32)
        patch = cv2.remap(
            isolated, map_x - left, map_y - top, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        amplitude = float(np.linalg.norm(patch))

        if amplitude < 0.05:
            continue

        patch /= amplitude
        descriptor = cv2.resize(component.astype(np.float32), (12, 16)).ravel()
        descriptor /= max(float(np.linalg.norm(descriptor)), 1e-8)
        candidates.append(GlyphPatch(center, float(step), patch, descriptor))

    if len(candidates) > maximum_shapes:
        order = sorted(
            range(len(candidates)),
            key=lambda index: (candidates[index].center_xy[1],
                               candidates[index].center_xy[0]),
        )
        selected = np.linspace(0, len(order) - 1, maximum_shapes).round().astype(int)
        candidates = [candidates[order[index]] for index in selected]

    return candidates


def register_shapes(first, second, *, minimum_correlation=0.985):
    if first.image.shape != second.image.shape or first.image.ndim != 2:
        raise ValueError("Shape registration requires equal two-dimensional patches")

    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-6)
    transforms = []
    correlations = []

    try:
        for template, observed in ((first.image, second.image),
                                   (second.image, first.image)):
            correlation, transform = cv2.findTransformECC(
                template, observed, np.eye(2, 3, dtype=np.float32),
                cv2.MOTION_AFFINE, criteria, None, 3,
            )
            transforms.append(np.vstack((transform, [0, 0, 1])))
            correlations.append(float(correlation))

    except cv2.error:
        return None

    if not np.isfinite(transforms).all() or min(correlations) < minimum_correlation:
        return None

    forward, reverse = transforms
    singular = np.linalg.svd(forward[:2, :2], compute_uv=False)

    if np.linalg.det(forward[:2, :2]) <= 0 or not (0.5 <= singular.min() <= singular.max() <= 2):
        return None

    side = first.image.shape[0] - 1
    probes = np.array([[0, 0, 1], [side, 0, 1], [side, side, 1], [0, side, 1]])
    cycle = probes @ (reverse @ forward - np.eye(3)).T
    cycle_rms = float(np.sqrt(np.mean(np.sum(cycle[:, :2] ** 2, axis=1))))

    if cycle_rms > 0.35:
        return None

    differential = forward[:2, :2] * (second.pixel_step / first.pixel_step)
    return differential, min(correlations), cycle_rms


def shape_relations(shapes, *, neighbors=5, minimum_correlation=0.985):
    if len(shapes) < 2:
        return []

    descriptors = np.stack([shape.descriptor for shape in shapes])
    tree = cKDTree(descriptors)
    _, nearest = tree.query(descriptors, k=min(neighbors + 1, len(shapes)))
    relations = []
    visited = set()

    for first, candidates in enumerate(np.atleast_2d(nearest)):
        for second in candidates:
            first_index, second_index = sorted((first, int(second)))

            if first_index == second_index or (first_index, second_index) in visited:
                continue

            visited.add((first_index, second_index))
            left, right = shapes[first_index], shapes[second_index]

            if np.linalg.norm(left.center_xy - right.center_xy) < 24:
                continue

            registered = register_shapes(
                left, right, minimum_correlation=minimum_correlation
            )

            if registered is None:
                continue

            transform, correlation, cycle = registered
            relations.append(ShapeRelation(
                first_index, second_index, transform, correlation, cycle
            ))

    return relations


def unit_nodes(grid_hw):
    if len(grid_hw) != 2 or any(type(size) is not int or size < 3 for size in grid_hw):
        raise ValueError("A chart needs two integer dimensions of at least three")

    y, x = np.meshgrid(
        np.linspace(0, 1, grid_hw[0]), np.linspace(0, 1, grid_hw[1]), indexing="ij"
    )
    return np.stack((x, y), axis=-1)


def chart_stencil(points, grid_hw):
    points = np.asarray(points, dtype=float).reshape(-1, 2)

    if not np.isfinite(points).all() or (points < -1e-9).any() or (points > 1 + 1e-9).any():
        raise ValueError("Chart observations must lie inside the complete unit domain")

    height, width = grid_hw
    positions = np.clip(points, 0, 1) * [width - 1, height - 1]
    columns = np.floor(positions[:, 0]).astype(int).clip(0, width - 2)
    rows = np.floor(positions[:, 1]).astype(int).clip(0, height - 2)
    x, y = positions[:, 0] - columns, positions[:, 1] - rows
    indices = np.stack((rows * width + columns, rows * width + columns + 1,
                        (rows + 1) * width + columns,
                        (rows + 1) * width + columns + 1), axis=-1)
    weights = np.stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), axis=-1)
    derivative_x = np.stack((-(1 - y), 1 - y, -y, y), axis=-1) * (width - 1)
    derivative_y = np.stack((-(1 - x), -x, 1 - x, x), axis=-1) * (height - 1)
    return indices, weights, np.stack((derivative_x, derivative_y), axis=1)


def chart_values(field, points):
    field = np.asarray(field, dtype=float)
    indices, weights, derivatives = chart_stencil(points, field.shape[:2])
    values = field.reshape(-1, 2)[indices]
    mapped = np.einsum("nk,nkc->nc", weights, values)
    jacobians = np.einsum("ndk,nkc->ncd", derivatives, values)
    return mapped, jacobians


def minimum_chart_determinant(field):
    height, width = field.shape[:2]
    across = field[:-1, 1:] - field[:-1, :-1]
    down = field[1:, :-1] - field[:-1, :-1]
    cross = field[1:, 1:] - field[1:, :-1] - field[:-1, 1:] + field[:-1, :-1]
    determinants = []

    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        first = (across + y * cross) * (width - 1)
        second = (down + x * cross) * (height - 1)
        determinants.append(first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0])

    return float(np.min(determinants))


def relation_matrix(positions, relations, frame_hw, grid_hw):
    scale = np.array(frame_hw[::-1], dtype=float) - 1
    coordinates = np.asarray(positions, dtype=float) / scale
    indices, _, derivatives = chart_stencil(coordinates, grid_hw)
    row_indices, columns, coefficients = [], [], []

    for pair_index, relation in enumerate(relations):
        transform = relation.first_to_second * scale[None, :] / scale[:, None]
        first = relation.first
        second = relation.second

        for axis in range(2):
            row = pair_index * 2 + axis
            row_indices.extend([row] * 8)
            columns.extend(indices[first])
            columns.extend(indices[second])
            coefficients.extend(derivatives[first, axis])
            coefficients.extend(-np.einsum("d,dk->k", transform[:, axis], derivatives[second]))

    return sparse.coo_matrix(
        (coefficients, (row_indices, columns)),
        shape=(2 * len(relations), int(np.prod(grid_hw))),
    ).tocsr()


def smoothness_matrix(grid_hw):
    height, width = grid_hw
    rows, columns, coefficients = [], [], []
    count = 0

    for row in range(1, height - 1):
        for column in range(1, width - 1):
            center = row * width + column

            for before, after, scale in (
                (center - 1, center + 1, (width - 1) ** 2),
                (center - width, center + width, (height - 1) ** 2),
            ):
                rows.extend([count] * 3)
                columns.extend([before, center, after])
                coefficients.extend([scale, -2 * scale, scale])
                count += 1

    return sparse.coo_matrix(
        (coefficients, (rows, columns)), shape=(count, height * width)
    ).tocsr()


def fit_shape_bundle(positions, relations, frame_hw, *, grid_hw=(25, 19), smoothness=0.005):
    identity = unit_nodes(grid_hw)
    coordinates = identity.reshape(-1, 2)

    if not np.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("Positive finite chart smoothness is required")

    if not relations:
        return identity, {"relations": 0, "correction_fraction": 0.0}

    data = relation_matrix(positions, relations, frame_hw, grid_hw)
    smooth = smoothness_matrix(grid_hw) * smoothness
    prior = sparse.eye(len(coordinates), format="csr") * 0.02
    boundary = np.zeros(grid_hw, dtype=bool)
    boundary[[0, -1]] = True
    boundary[:, [0, -1]] = True
    fixed = np.flatnonzero(boundary.ravel())
    free = np.flatnonzero(~boundary.ravel())
    field = coordinates.copy()
    weights = np.ones(len(relations))
    solver_status = []

    for _ in range(4):
        weighted = sparse.diags(np.repeat(np.sqrt(weights), 2)) @ data
        system = sparse.vstack((weighted, smooth, prior), format="csr")
        targets = np.vstack((np.zeros((data.shape[0], 2)), smooth @ coordinates,
                             prior @ coordinates))
        targets -= system[:, fixed] @ coordinates[fixed]

        for component in range(2):
            solution = lsmr(
                system[:, free], targets[:, component],
                atol=1e-9, btol=1e-9, maxiter=1500,
            )
            field[free, component] = solution[0]
            solver_status.append(int(solution[1]))

        residual = (data @ field).reshape(len(relations), 2, 2)
        norms = np.linalg.norm(residual, axis=(1, 2))
        weights = np.minimum(1, 0.03 / np.maximum(norms, 1e-12))

    fitted = field.reshape(*grid_hw, 2)
    fraction = 1.0

    while minimum_chart_determinant(identity + fraction * (fitted - identity)) < 0.1:
        fraction *= 0.5

        if fraction < 1 / 1024:
            raise ValueError("Repeated-shape constraints did not admit a usable chart")

    fitted = identity + fraction * (fitted - identity)
    before = np.linalg.norm((data @ coordinates).reshape(-1, 2, 2), axis=(1, 2))
    after = np.linalg.norm((data @ fitted.reshape(-1, 2)).reshape(-1, 2, 2), axis=(1, 2))
    return fitted, {
        "relations": len(relations),
        "correction_fraction": fraction,
        "relative_jacobian_residual_before_median": float(np.median(before)),
        "relative_jacobian_residual_after_median": float(np.median(after)),
        "minimum_chart_determinant": minimum_chart_determinant(fitted),
        "solver_status": solver_status,
    }


def invert_shape_chart(field, *, output_hw=(89, 61)):
    if minimum_chart_determinant(field) <= 0:
        raise ValueError("The repeated-shape chart contains a foldover")

    target = unit_nodes(output_hw).reshape(-1, 2)
    points = target.copy()

    for _ in range(40):
        values, jacobians = chart_values(field, points)
        residual = values - target

        if np.linalg.norm(residual, axis=-1).max() < 1e-8:
            return points.reshape(*output_hw, 2)

        step = np.linalg.solve(jacobians, residual[..., None])[..., 0]
        fraction = 1.0
        maximum = np.linalg.norm(residual, axis=-1).max()

        for _ in range(15):
            proposed = np.clip(points - step * fraction, 0, 1)
            mapped, _ = chart_values(field, proposed)

            if np.linalg.norm(mapped - target, axis=-1).max() < maximum:
                points = proposed
                break

            fraction *= 0.5

        else:
            raise ValueError("The repeated-shape chart inverse did not converge")

    raise ValueError("The repeated-shape chart inverse exceeded its iteration budget")
