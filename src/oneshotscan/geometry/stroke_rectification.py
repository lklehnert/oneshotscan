"""Positive separable material charts fitted to measured printed stroke widths."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from oneshotscan.geometry.resample import as_float_image


def _page_contour(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    background = np.median(border, axis=0)
    contrast = np.linalg.norm(image - background, axis=-1) / np.sqrt(3)
    encoded = np.rint(np.clip(contrast, 0, 1) * 255).astype(np.uint8)
    _, binary = cv2.threshold(encoded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []

    for contour in contours:
        fraction = cv2.contourArea(contour) / gray.size

        if not 0.02 < fraction < 0.98 or len(contour) < 12:
            continue

        xy = contour[:, 0]
        touching = (
            (xy[:, 0] == 0)
            | (xy[:, 1] == 0)
            | (xy[:, 0] == image.shape[1] - 1)
            | (xy[:, 1] == image.shape[0] - 1)
        )

        if touching.mean() > 0.03:
            continue

        region = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillPoly(region, [contour], 1)
        brightness = float(np.median(gray[region > 0]))
        candidates.append((fraction * (0.25 + brightness), xy, region))

    if not candidates:
        raise ValueError("No isolated contrast page contour")

    _, contour, mask = max(candidates, key=lambda item: item[0])
    following = np.roll(contour, -1, axis=0)
    area = np.sum(contour[:, 0] * following[:, 1] - contour[:, 1] * following[:, 0])

    if area < 0:
        contour = contour[::-1].copy()

    return contour, mask.astype(bool)


def _boundary_chains(contour):
    polygon = contour.astype(np.float32).reshape(-1, 1, 2)
    perimeter = cv2.arcLength(polygon, True)
    vertices = None

    for fraction in np.linspace(0.005, 0.08, 31):
        approximation = cv2.approxPolyDP(polygon, fraction * perimeter, True)[:, 0]

        if len(approximation) == 4:
            vertices = approximation
            break

    if vertices is None:
        vertices = cv2.boxPoints(cv2.minAreaRect(contour.astype(np.float32)))

    corners = [
        int(np.argmin(np.linalg.norm(contour - vertex, axis=-1))) for vertex in vertices
    ]

    if len(set(corners)) != 4:
        raise ValueError("Contrast contour does not supply four distinct corners")

    corners = sorted(corners)
    first = int(np.argmin(contour[corners].sum(axis=-1)))
    corners = corners[first:] + corners[:first]
    chains = []

    for index in range(4):
        begin = corners[index]
        end = corners[(index + 1) % 4]
        indices = (
            np.arange(begin, end + 1)
            if end > begin
            else np.r_[np.arange(begin, len(contour)), np.arange(end + 1)]
        )
        chains.append(contour[indices].astype(float))

    return chains


def _resample_chain(chain, count):
    distances = np.linalg.norm(np.diff(chain, axis=0), axis=-1)
    length = np.r_[0, np.cumsum(distances)]
    target = np.linspace(0, length[-1], count)
    return np.column_stack(
        [np.interp(target, length, chain[:, axis]) for axis in (0, 1)]
    )


def contrast_page_mesh(photo, *, mesh_hw=(33, 25)):
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[2] != 3 or min(mesh_hw) < 2:
        raise ValueError("A source RGB image and at least a 2 by 2 mesh are required")

    contour, mask = _page_contour(image)
    chains = _boundary_chains(contour)
    rows, columns = mesh_hw
    top = _resample_chain(chains[0], columns)
    right = _resample_chain(chains[1], rows)
    bottom = _resample_chain(chains[2][::-1], columns)
    left = _resample_chain(chains[3][::-1], rows)
    v, u = np.meshgrid(
        np.linspace(0, 1, rows), np.linspace(0, 1, columns), indexing="ij"
    )
    bilinear = (1 - v)[..., None] * (
        (1 - u)[..., None] * top[0] + u[..., None] * top[-1]
    ) + v[..., None] * ((1 - u)[..., None] * bottom[0] + u[..., None] * bottom[-1])
    mesh = (
        (1 - v)[..., None] * top
        + v[..., None] * bottom
        + (1 - u)[..., None] * left[:, None]
        + u[..., None] * right[:, None]
        - bilinear
    )
    across = np.linalg.norm(np.diff(mesh, axis=1), axis=-1).sum(axis=1).mean()
    down = np.linalg.norm(np.diff(mesh, axis=0), axis=-1).sum(axis=0).mean()
    return mesh, mask, float(across / down)


def sample_chart(mesh, points):
    points = np.asarray(points, dtype=float)
    rows, columns = mesh.shape[:2]
    scaled = np.clip(points, 0, 1) * [columns - 1, rows - 1]
    cell = np.minimum(np.floor(scaled).astype(int), [columns - 2, rows - 2])
    x, y = cell.T
    a, b = (scaled - cell).T
    p00 = mesh[y, x]
    p10 = mesh[y, x + 1]
    p01 = mesh[y + 1, x]
    p11 = mesh[y + 1, x + 1]
    value = (
        ((1 - a) * (1 - b))[:, None] * p00
        + (a * (1 - b))[:, None] * p10
        + ((1 - a) * b)[:, None] * p01
        + (a * b)[:, None] * p11
    )
    du = ((1 - b)[:, None] * (p10 - p00) + b[:, None] * (p11 - p01)) * (columns - 1)
    dv = ((1 - a)[:, None] * (p01 - p00) + a[:, None] * (p11 - p10)) * (rows - 1)
    return value, np.stack((du, dv), axis=-1)


def inverse_chart(mesh, source):
    source = np.asarray(source, dtype=float)
    corners = mesh[[0, 0, -1, -1], [0, -1, -1, 0]].astype(np.float32)
    transform = cv2.getPerspectiveTransform(
        corners, np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    )
    q = cv2.perspectiveTransform(source.astype(np.float64)[None], transform)[0]
    q = np.clip(q, 0, 1)
    supported = np.ones(len(q), dtype=bool)

    for _ in range(16):
        value, jacobian = sample_chart(mesh, q)
        supported &= np.linalg.det(jacobian) > 1e-5
        safe = jacobian.copy()
        safe[~supported] = np.eye(2)
        update = np.linalg.solve(safe, (value - source)[..., None])[..., 0]
        q = np.clip(q - update, 0, 1)

    value, jacobian = sample_chart(mesh, q)
    supported &= np.linalg.norm(value - source, axis=-1) < 0.75
    supported &= ((q > 0.002) & (q < 0.998)).all(axis=-1)
    return q, jacobian, supported


def positive_axis(log_slopes):
    values = np.r_[log_slopes, 0.0]
    slopes = np.exp(values - np.max(values))
    return np.r_[0.0, np.cumsum(slopes)] / slopes.sum()


def axis_values(q, knots):
    bins = len(knots) - 1
    scaled = np.clip(q, 0, 1) * bins
    index = np.minimum(scaled.astype(int), bins - 1)
    fraction = scaled - index
    increment = knots[index + 1] - knots[index]
    return knots[index] + fraction * increment, increment * bins


def _fit_inputs(mesh, rays):
    if len(rays.start_xy) < 64:
        raise ValueError("Fewer than 64 opposite-edge stroke observations")

    start, jacobian, supported_start = inverse_chart(mesh, rays.start_xy)
    end, _, supported_end = inverse_chart(mesh, rays.end_xy)
    delta_source = rays.end_xy - rays.start_xy
    supported = (
        supported_start & supported_end & (np.linalg.norm(delta_source, axis=-1) > 1.5)
    )
    indices = np.flatnonzero(supported)

    if len(indices) < 64:
        raise ValueError("Fewer than 64 supported opposite-edge stroke observations")

    tangent_source = np.column_stack((-delta_source[:, 1], delta_source[:, 0]))
    tangent = np.linalg.solve(jacobian[indices], tangent_source[indices, :, None])[
        ..., 0
    ]
    directions = tangent / np.maximum(
        np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-8
    )
    design = np.column_stack(
        (
            directions[:, 0] ** 2,
            2 * directions[:, 0] * directions[:, 1],
            directions[:, 1] ** 2,
        )
    )
    singular = np.linalg.svd(design, compute_uv=False)

    if singular[-1] / singular[0] < 0.025:
        raise ValueError("Stroke directions do not constrain a 2D width metric")

    weight = rays.confidence[indices]
    weight = np.sqrt(weight / max(float(np.median(weight)), 1e-8))
    return start[indices], end[indices], tangent, weight, indices, singular


def fit_stroke_chart(mesh, rays, initial_ratio, *, bins=8):
    start, end, tangent, weight, indices, singular = _fit_inputs(mesh, rays)
    midpoint = 0.5 * (start + end)

    def parameters(vector):
        horizontal = positive_axis(vector[: bins - 1])
        vertical = positive_axis(vector[bins - 1 : 2 * bins - 2])
        return horizontal, vertical, np.exp(vector[-2])

    def measured_widths(vector):
        horizontal, vertical, height = parameters(vector)
        first = np.column_stack(
            (
                axis_values(start[:, 0], horizontal)[0],
                height * axis_values(start[:, 1], vertical)[0],
            )
        )
        second = np.column_stack(
            (
                axis_values(end[:, 0], horizontal)[0],
                height * axis_values(end[:, 1], vertical)[0],
            )
        )
        derivative = np.column_stack(
            (
                axis_values(midpoint[:, 0], horizontal)[1],
                height * axis_values(midpoint[:, 1], vertical)[1],
            )
        )
        along = derivative * tangent
        delta = second - first
        cross = delta[:, 0] * along[:, 1] - delta[:, 1] * along[:, 0]
        width = np.abs(cross) / np.maximum(np.linalg.norm(along, axis=-1), 1e-10)
        return np.maximum(width, 1e-9)

    initial = np.zeros(2 * bins)
    initial[-2] = np.log(1 / initial_ratio)
    initial[-1] = np.median(np.log(measured_widths(initial)))

    def objective(vector):
        residual = weight * (np.log(measured_widths(vector)) - vector[-1])
        smooth = (
            0.3
            * np.r_[
                np.diff(vector[: bins - 1]),
                np.diff(vector[bins - 1 : 2 * bins - 2]),
            ]
        )
        prior = 0.1 * vector[: 2 * bins - 2]
        ratio_prior = np.array([0.05 * (vector[-2] - initial[-2])])
        return np.r_[residual, smooth, prior, ratio_prior]

    lower = np.r_[np.full(2 * bins - 2, -2.0), np.log(0.1), -16.0]
    upper = np.r_[np.full(2 * bins - 2, 2.0), np.log(10.0), 0.0]
    fitted = least_squares(
        objective,
        initial,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.15,
        max_nfev=80,
    )
    horizontal, vertical, height = parameters(fitted.x)
    widths = measured_widths(fitted.x)
    diagnostics = {
        "fitted_stroke_count": int(len(indices)),
        "width_log_residual_median": float(
            np.median(np.abs(np.log(widths) - fitted.x[-1]))
        ),
        "direction_design_singular_ratio": float(singular[-1] / singular[0]),
        "optimizer_evaluations": int(fitted.nfev),
        "optimizer_success": bool(fitted.success),
        "source_cue_xy": (
            0.5 * (rays.start_xy[indices] + rays.end_xy[indices])
        ).tolist(),
        "fitted_ray_indices": indices.tolist(),
        "intrinsic_stroke_width_material_units": float(np.exp(fitted.x[-1])),
    }
    return horizontal, vertical, float(1 / height), diagnostics


def inverse_separable_mesh(mesh, horizontal, vertical, *, output_hw=(89, 61)):
    rows, columns = output_hw
    u = np.interp(
        np.linspace(0, 1, columns), horizontal, np.linspace(0, 1, len(horizontal))
    )
    v = np.interp(np.linspace(0, 1, rows), vertical, np.linspace(0, 1, len(vertical)))
    qv, qu = np.meshgrid(v, u, indexing="ij")
    sampled, jacobian = sample_chart(mesh, np.column_stack((qu.ravel(), qv.ravel())))

    if (np.linalg.det(jacobian) <= 1e-5).any():
        raise ValueError("Contrast boundary chart contains a foldover")

    return sampled.reshape(rows, columns, 2)
