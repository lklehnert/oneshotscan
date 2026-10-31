"""Local metric constraints from naturally printed concentric ellipse pairs.

The hypothesis is that a pair was circular in paper coordinates. Concentric
ellipses alone cannot establish that hypothesis, so detections remain scored
observations and never become supplied geometry or camera calibration.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class RingObservation:
    center_xy: np.ndarray
    covariance: np.ndarray
    score: float
    outer_residual: float
    inner_residual: float
    shape_disagreement: float


def ellipse_covariance(ellipse):
    center, diameters, angle = ellipse
    radii = np.asarray(diameters, dtype=float) / 2
    radians = np.deg2rad(angle)
    rotation = np.array(
        [[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]]
    )
    covariance = (rotation * (radii**2)[None]) @ rotation.T
    return np.asarray(center, dtype=float), covariance


def contour_ellipse_residual(contour, center, covariance):
    offsets = np.asarray(contour, dtype=float).reshape(-1, 2) - center
    squared = np.einsum("ni,ij,nj->n", offsets, np.linalg.inv(covariance), offsets)
    return float(np.sqrt(np.mean((np.sqrt(np.maximum(squared, 0)) - 1) ** 2)))


def normalized_covariance(covariance):
    covariance = np.asarray(covariance, dtype=float)

    if covariance.shape[-2:] != (2, 2) or not np.isfinite(covariance).all():
        raise ValueError("Ellipse covariances must be finite two-by-two matrices")

    determinant = np.linalg.det(covariance)

    if (determinant <= 0).any() or (np.linalg.eigvalsh(covariance) <= 0).any():
        raise ValueError("Ellipse covariances must be positive definite")

    return covariance / np.sqrt(determinant)[..., None, None]


def detect_concentric_rings(photo, valid=None, *, maximum_rings=400):
    source = as_float_image(photo, copy=False)

    if source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("Conic observations require an RGB photograph")

    if type(maximum_rings) is not int or not 1 <= maximum_rings <= 2000:
        raise ValueError("The ring budget must be an integer in 1..2000")

    if valid is None:
        valid = np.ones(source.shape[:2], dtype=bool)

    valid = np.asarray(valid, dtype=bool)

    if valid.shape != source.shape[:2]:
        raise ValueError("The conic support mask must match the photograph")

    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        np.rint(gray * 255).astype(np.uint8),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        35,
        10,
    )
    binary[~valid] = 0
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    if hierarchy is None:
        return []

    observations = []

    for index, relation in enumerate(hierarchy[0]):
        child = int(relation[2])

        if (
            child < 0
            or relation[3] >= 0
            or min(len(contours[index]), len(contours[child])) < 16
        ):
            continue

        outer_center, outer = ellipse_covariance(cv2.fitEllipse(contours[index]))
        inner_center, inner = ellipse_covariance(cv2.fitEllipse(contours[child]))
        radii = np.sqrt(np.maximum(np.linalg.eigvalsh(outer), 0))

        if (
            not 4 <= radii.min() <= radii.max() <= 100
            or radii.max() / radii.min() > 3.5
            or np.linalg.eigvalsh(inner).min() <= 1e-8
        ):
            continue

        outer_error = contour_ellipse_residual(contours[index], outer_center, outer)
        inner_error = contour_ellipse_residual(contours[child], inner_center, inner)
        outer_shape = normalized_covariance(outer)
        inner_shape = normalized_covariance(inner)
        disagreement = float(
            np.linalg.norm(inner_shape - outer_shape) / np.linalg.norm(outer_shape)
        )
        center_error = float(np.linalg.norm(inner_center - outer_center) / radii.min())
        inner_scale = float((np.linalg.det(inner) / np.linalg.det(outer)) ** 0.25)

        if not (
            0.2 <= inner_scale <= 0.9
            and max(outer_error, inner_error) <= 0.10
            and disagreement <= 0.18
            and center_error <= 0.18
        ):
            continue

        score = float(
            np.exp(
                -((outer_error / 0.07) ** 2)
                - (inner_error / 0.07) ** 2
                - (disagreement / 0.10) ** 2
                - (center_error / 0.10) ** 2
            )
        )
        observations.append(
            RingObservation(
                outer_center, outer, score, outer_error, inner_error, disagreement
            )
        )

    return sorted(observations, key=lambda item: item.score, reverse=True)[
        :maximum_rings
    ]


def metric_isotropy_residual(jacobians, covariances):
    jacobians = np.asarray(jacobians, dtype=float)
    covariances = normalized_covariance(covariances)
    metric = jacobians @ covariances @ np.swapaxes(jacobians, -1, -2)
    trace = np.trace(metric, axis1=-2, axis2=-1)

    if not np.isfinite(metric).all() or (trace <= 1e-12).any():
        raise ValueError("Conic metric estimates must have positive finite trace")

    return np.stack(
        (
            (metric[..., 0, 0] - metric[..., 1, 1]) / trace,
            2 * metric[..., 0, 1] / trace,
        ),
        axis=-1,
    )


def chart_nodes(grid_hw):
    if len(grid_hw) != 2 or any(
        type(value) is not int or value < 3 for value in grid_hw
    ):
        raise ValueError("A chart requires two integer dimensions of at least three")

    height, width = grid_hw
    y, x = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    return np.stack((x, y), axis=-1)


def chart_samples(field, points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)

    if (
        not np.isfinite(points).all()
        or (points < -1e-9).any()
        or (points > 1 + 1e-9).any()
    ):
        raise ValueError("Conic chart samples must lie inside the unit page")

    height, width = field.shape[:2]
    locations = np.clip(points, 0, 1) * [width - 1, height - 1]
    columns = np.floor(locations[:, 0]).astype(int).clip(0, width - 2)
    rows = np.floor(locations[:, 1]).astype(int).clip(0, height - 2)
    x, y = locations[:, 0] - columns, locations[:, 1] - rows
    indices = np.stack(
        (
            rows * width + columns,
            rows * width + columns + 1,
            (rows + 1) * width + columns,
            (rows + 1) * width + columns + 1,
        ),
        axis=-1,
    )
    values = field.reshape(-1, 2)[indices]
    weights = np.stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y), axis=-1)
    derivative_x = np.stack((y - 1, 1 - y, -y, y), axis=-1) * (width - 1)
    derivative_y = np.stack((x - 1, -x, 1 - x, x), axis=-1) * (height - 1)
    mapped = np.einsum("nk,nkc->nc", weights, values)
    jacobian = np.stack(
        (
            np.einsum("nk,nkc->nc", derivative_x, values),
            np.einsum("nk,nkc->nc", derivative_y, values),
        ),
        axis=-1,
    )
    return mapped, jacobian, indices


def conic_jacobian_pattern(observed_indices, grid_hw, free):
    index_to_free = {node: index for index, node in enumerate(free)}
    data_rows = 2 * len(observed_indices)
    count = len(free)
    variables = 1 + 2 * count
    smooth_rows = 4 * count
    prior_rows = 2 * count + 1
    pattern = sparse.lil_matrix(
        (data_rows + smooth_rows + prior_rows, variables), dtype=int
    )
    pattern[:data_rows, 0] = 1

    for observation, nodes in enumerate(observed_indices):
        for node in nodes:
            if node in index_to_free:
                first = 1 + 2 * index_to_free[node]
                pattern[2 * observation : 2 * observation + 2, first : first + 2] = 1

    height, width = grid_hw

    for row in range(1, height - 1):
        for column in range(1, width - 1):
            ordinal = (row - 1) * (width - 2) + column - 1
            center = row * width + column

            for direction, nodes in enumerate(
                (
                    (center - 1, center, center + 1),
                    (center - width, center, center + width),
                )
            ):
                for component in range(2):
                    residual_row = (
                        data_rows + direction * 2 * count + 2 * ordinal + component
                    )

                    for node in nodes:
                        if node in index_to_free:
                            variable = 1 + 2 * index_to_free[node] + component
                            pattern[residual_row, variable] = 1

    prior_start = data_rows + smooth_rows

    for variable in range(1, variables):
        pattern[prior_start + variable - 1, variable] = 1

    pattern[-1, 0] = 1
    return pattern.tocsr()


def fit_conic_chart(observations, frame_hw, initial_aspect, *, grid_hw=(13, 11)):
    if (
        len(grid_hw) != 2
        or any(type(value) is not int or not 3 <= value <= 33 for value in grid_hw)
        or not np.isfinite(initial_aspect)
        or not 0.05 <= initial_aspect <= 20
    ):
        raise ValueError("A bounded complete conic chart and page aspect are required")

    identity = chart_nodes(grid_hw)

    if not observations:
        return (
            identity,
            float(initial_aspect),
            {"rings": 0, "optimization_evaluations": 0},
        )

    scale = np.array(frame_hw[::-1], dtype=float) - 1
    centers = np.stack([observation.center_xy for observation in observations]) / scale
    covariances = np.array(
        [observation.covariance for observation in observations], dtype=float
    )
    covariances /= scale[None, :, None] * scale[None, None, :]
    confidence = np.sqrt(np.maximum([item.score for item in observations], 1e-5))
    boundary = np.zeros(grid_hw, dtype=bool)
    boundary[[0, -1]] = True
    boundary[:, [0, -1]] = True
    free = np.flatnonzero(~boundary.ravel())
    _, _, observed_indices = chart_samples(identity, centers)
    variables = 1 + 2 * len(free)
    data_rows = 2 * len(observations)
    pattern = conic_jacobian_pattern(observed_indices, grid_hw, free)

    def decode(parameters):
        displacement = np.zeros_like(identity).reshape(-1, 2)
        displacement[free] = parameters[1:].reshape(-1, 2)
        field = identity + displacement.reshape(*grid_hw, 2)
        return field, float(np.exp(parameters[0]))

    def residual(parameters):
        field, aspect = decode(parameters)
        _, jacobians, _ = chart_samples(field, centers)
        jacobians[:, 0] *= aspect
        conic = metric_isotropy_residual(jacobians, covariances) * confidence[:, None]
        displacement = field - identity
        horizontal = np.diff(displacement, n=2, axis=1)[1:-1] * (grid_hw[1] - 1) ** 2
        vertical = np.diff(displacement, n=2, axis=0)[:, 1:-1] * (grid_hw[0] - 1) ** 2
        smooth = np.concatenate((horizontal.ravel(), vertical.ravel())) * 0.01
        prior = np.concatenate(
            (parameters[1:] * 0.05, [(parameters[0] - np.log(initial_aspect)) * 0.1])
        )
        return np.concatenate((conic.ravel(), smooth, prior))

    parameters = np.zeros(variables)
    parameters[0] = np.log(initial_aspect)

    if pattern.shape != (len(residual(parameters)), len(parameters)):
        raise ValueError("The conic Jacobian pattern does not match its residual")

    lower = np.full(variables, -0.3)
    upper = np.full(variables, 0.3)
    lower[0], upper[0] = np.log(0.05), np.log(20)
    fitted = least_squares(
        residual,
        parameters,
        jac_sparsity=pattern,
        bounds=(lower, upper),
        max_nfev=80,
        loss="soft_l1",
        f_scale=0.03,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    field, aspect = decode(fitted.x)
    return (
        field,
        aspect,
        {
            "rings": len(observations),
            "optimization_evaluations": int(fitted.nfev),
            "optimizer_status": int(fitted.status),
            "initial_conic_residual_rms": float(
                np.sqrt(np.mean(residual(parameters)[:data_rows] ** 2))
            ),
            "final_conic_residual_rms": float(
                np.sqrt(np.mean(residual(fitted.x)[:data_rows] ** 2))
            ),
        },
    )


def invert_conic_chart(field, *, output_hw=(89, 61)):
    target = chart_nodes(output_hw).reshape(-1, 2)
    points = target.copy()

    for _ in range(50):
        values, jacobians, _ = chart_samples(field, points)

        if (np.linalg.det(jacobians) <= 0.02).any():
            raise ValueError("The inferred conic chart contains a foldover")

        residual = values - target

        if np.linalg.norm(residual, axis=-1).max() < 1e-7:
            return points.reshape(*output_hw, 2)

        step = np.linalg.solve(jacobians, residual[..., None])[..., 0]
        points = np.clip(points - step * 0.7, 0, 1)

    raise ValueError("The conic chart inverse did not converge over the complete page")
