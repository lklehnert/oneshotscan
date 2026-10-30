"""Reconstruct a paper chart from closed-ink incidence constraints."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import lstsq

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class IncidenceTrace:
    axis: int
    points: np.ndarray
    cycle: int


@dataclass(frozen=True)
class IncidenceEvidence:
    source_to_chart: np.ndarray
    domain: np.ndarray
    boundary: tuple[np.ndarray, ...]
    traces: tuple[IncidenceTrace, ...]
    mask: np.ndarray
    ratio: float
    diagnostics: dict


def project_points(matrix, points):
    points = np.asarray(points, dtype=float)
    projected = np.column_stack((points.reshape(-1, 2), np.ones(points.size // 2)))
    projected = projected @ np.asarray(matrix, dtype=float).T

    if not np.isfinite(projected).all() or (np.abs(projected[:, 2]) < 1e-10).any():
        raise ValueError("The inferred projective chart crosses its horizon")

    result = projected[:, :2] / projected[:, 2:]
    return result.reshape(points.shape)


def sample_polyline(points, count):
    points = np.asarray(points, dtype=float)
    lengths = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=-1).cumsum()]

    if len(points) < 2 or lengths[-1] <= 0:
        raise ValueError("An observed curve needs nonzero extent")

    positions = np.linspace(0, lengths[-1], count)
    return np.column_stack(
        [np.interp(positions, lengths, points[:, axis]) for axis in (0, 1)]
    )


def ordered_corner_indices(contour):
    contour = np.asarray(contour, dtype=np.float32)
    rectangle = cv2.boxPoints(cv2.minAreaRect(contour))
    center = rectangle.mean(axis=0)
    angles = np.arctan2(rectangle[:, 1] - center[1], rectangle[:, 0] - center[0])
    rectangle = rectangle[np.argsort(angles)]
    rectangle = np.roll(rectangle, -int(np.argmin(rectangle.sum(axis=-1))), axis=0)
    indices = np.array(
        [np.linalg.norm(contour - corner, axis=-1).argmin() for corner in rectangle]
    )

    if len(set(indices.tolist())) != 4:
        raise ValueError("The detected object lacks four distinct corner regions")

    gaps = (np.roll(indices, -1) - indices) % len(contour)

    if gaps.sum() != len(contour) or gaps.min() < 2:
        raise ValueError("The inferred corner order does not describe a complete cycle")

    return indices


def split_cycle(contour, indices, *, samples=32):
    result = []

    for index in range(4):
        first, last = int(indices[index]), int(indices[(index + 1) % 4])
        count = (last - first) % len(contour)
        points = contour[(first + np.arange(count + 1)) % len(contour)]
        result.append(sample_polyline(points, samples))

    return tuple(result)


def tangent_page_corners(contour, indices):
    """Intersect edge tangents outside rounded pixel-contour corners."""
    curves = split_cycle(contour, indices, samples=64)
    corners = []

    def tangent(points):
        center = points.mean(axis=0)
        _, _, directions = np.linalg.svd(points - center, full_matrices=False)
        return center, directions[0]

    for index in range(4):
        incoming = curves[(index - 1) % 4][-10:-3]
        outgoing = curves[index][3:10]
        first_center, first_direction = tangent(incoming)
        second_center, second_direction = tangent(outgoing)
        system = np.column_stack((first_direction, -second_direction))

        if abs(np.linalg.det(system)) < 0.1:
            raise ValueError("A page corner lacks distinct adjacent edge tangents")

        distance = np.linalg.solve(system, second_center - first_center)[0]
        corner = first_center + distance * first_direction
        local_extent = min(
            np.linalg.norm(np.diff(curves[(index - 1) % 4], axis=0), axis=-1).sum(),
            np.linalg.norm(np.diff(curves[index], axis=0), axis=-1).sum(),
        )

        if np.linalg.norm(corner - contour[indices[index]]) > 0.1 * local_extent:
            raise ValueError("Adjacent edge tangents imply an unsupported page corner")

        corners.append(corner)

    return np.asarray(corners)


def watershed_page(photo, *, analysis_edge=900):
    height, width = photo.shape[:2]
    scale = min(1.0, analysis_edge / max(height, width))
    resized_hw = (max(64, round(height * scale)), max(64, round(width * scale)))
    image = cv2.resize(photo, resized_hw[::-1], interpolation=cv2.INTER_AREA)
    encoded = np.rint(image * 255).astype(np.uint8)
    lab = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2LAB)
    band = max(2, round(min(resized_hw) * 0.02))
    frame = np.ones(resized_hw, dtype=bool)
    frame[band:-band, band:-band] = False
    reference = np.median(lab[frame], axis=0)
    lightness = cv2.GaussianBlur(lab[..., 0], (0, 0), 2.0)
    saliency = lightness - reference[0]
    saliency += 0.5 * np.linalg.norm(lab[..., 1:] - reference[1:], axis=-1)
    threshold = max(3.0, float(np.quantile(saliency[~frame], 0.85)))
    seeds = (saliency >= threshold).astype(np.uint8)
    seeds[frame] = 0
    seeds = cv2.morphologyEx(seeds, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, statistics, centers = cv2.connectedComponentsWithStats(seeds)
    candidates = []

    for label in range(1, count):
        area = statistics[label, cv2.CC_STAT_AREA]
        centrality = np.linalg.norm(centers[label] / resized_hw[::-1] - 0.5)

        if area > 0.002 * np.prod(resized_hw):
            candidates.append((area / (1 + centrality), label))

    if not candidates:
        raise ValueError("RGB watershed found no interior page region")

    selected = max(candidates)[1]
    markers = np.zeros(resized_hw, dtype=np.int32)
    markers[labels == selected] = 2
    markers[frame] = 1
    markers = cv2.watershed(encoded, markers)
    foreground = (markers == 2).astype(np.uint8)
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        raise ValueError("RGB watershed produced no closed page boundary")

    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    area_fraction = cv2.contourArea(contour) / np.prod(resized_hw)
    x, y, box_width, box_height = cv2.boundingRect(contour)

    if (
        not 0.08 <= area_fraction <= 0.95
        or min(x, y) <= band
        or x + box_width >= resized_hw[1] - band
        or y + box_height >= resized_hw[0] - band
    ):
        raise ValueError("RGB watershed did not isolate a complete page")

    native_scale = np.array([width, height]) / np.array(resized_hw[::-1])
    contour = (contour.astype(float) + 0.5) * native_scale - 0.5

    if cv2.contourArea(contour.astype(np.float32), oriented=True) < 0:
        contour = contour[::-1].copy()

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
    return contour, mask.astype(bool), float(area_fraction)


def closed_ink_traces(photo, source_to_chart, page_mask, ratio, *, maximum_cycles=12):
    edge = 1000
    height, width = (
        (edge, max(160, round(edge * ratio)))
        if ratio <= 1
        else (max(160, round(edge / ratio)), edge)
    )
    chart_to_raster = np.diag([width - 1, height - 1, 1.0])
    transform = chart_to_raster @ source_to_chart
    chart = cv2.warpPerspective(photo, transform, (width, height))
    support = cv2.warpPerspective(
        page_mask.astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST
    )
    support = cv2.erode(support, np.ones((15, 15), np.uint8))
    gray = cv2.cvtColor(np.rint(chart * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9
    )
    ink[support == 0] = 0
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    candidates = []

    for raw in contours:
        contour = raw.reshape(-1, 2)
        area = cv2.contourArea(raw)
        perimeter = cv2.arcLength(raw, True)

        if (
            len(contour) < 24
            or not 0.001 <= area / (height * width) <= 0.75
            or perimeter < 80
        ):
            continue

        if cv2.contourArea(contour.astype(np.float32), oriented=True) < 0:
            contour = contour[::-1].copy()

        try:
            indices = ordered_corner_indices(contour)
            curves = split_cycle(contour, indices)
        except ValueError:
            continue

        span = max(3, round(0.02 * len(contour)))
        incoming = contour[indices] - contour[(indices - span) % len(contour)]
        outgoing = contour[(indices + span) % len(contour)] - contour[indices]
        denominators = np.linalg.norm(incoming, axis=-1) * np.linalg.norm(
            outgoing, axis=-1
        )
        cosine = (incoming * outgoing).sum(axis=-1) / np.maximum(denominators, 1e-9)

        if (np.arccos(np.clip(cosine, -1, 1)) < 0.45).any():
            continue

        spans = [np.ptp(curve, axis=0) for curve in curves]
        aligned = all(
            extent[index % 2] > 2.2 * max(extent[1 - index % 2], 1.0)
            for index, extent in enumerate(spans)
        )

        if not aligned:
            continue

        box = tuple(int(value // 8) for value in cv2.boundingRect(contour))
        candidates.append((perimeter, box, curves))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used = set()
    traces = []
    cycle_count = 0

    for _, box, curves in candidates:
        if box in used:
            continue

        used.add(box)

        for index, curve in enumerate(curves):
            points = curve / [width - 1, height - 1]
            traces.append(IncidenceTrace(1 - index % 2, points, cycle_count))

        cycle_count += 1

        if cycle_count >= maximum_cycles:
            break

    return tuple(traces), cycle_count


def extract_incidence(photo):
    source = as_float_image(photo, copy=False)

    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 64:
        raise ValueError(
            "Incidence reconstruction requires an RGB photograph >= 64 pixels"
        )

    contour, mask, area_fraction = watershed_page(source)
    indices = ordered_corner_indices(contour)
    corners = tangent_page_corners(contour, indices)
    targets = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    source_to_chart = cv2.getPerspectiveTransform(corners.astype(np.float32), targets)
    boundary = tuple(
        project_points(source_to_chart, curve)
        for curve in split_cycle(contour, indices, samples=64)
    )
    projected_contour = project_points(source_to_chart, contour)
    lower = np.minimum(projected_contour.min(axis=0), 0) - 0.04
    upper = np.maximum(projected_contour.max(axis=0), 1) + 0.04

    if ((upper - lower) > 10).any():
        raise ValueError("The inferred page chart is ill-conditioned")

    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=-1)
    ratio = float((lengths[0] + lengths[2]) / (lengths[1] + lengths[3]))

    if not 0.1 <= ratio <= 10:
        raise ValueError("The estimated page aspect is outside the supported range")

    traces, cycle_count = closed_ink_traces(source, source_to_chart, mask, ratio)
    return IncidenceEvidence(
        source_to_chart,
        np.stack((lower, upper)),
        boundary,
        traces,
        mask,
        ratio,
        {
            "page_detection": "automatic RGB watershed with border background seeds",
            "page_area_fraction": area_fraction,
            "closed_ink_cycles": cycle_count,
            "ink_traces": len(traces),
            "junctions": cycle_count * 4,
            "aspect_estimation": "opposite projected corner-edge lengths",
            "camera_intrinsics_used": False,
            "known_text_or_font_used": False,
        },
    )


def chart_nodes(domain, grid_hw):
    domain = np.asarray(domain, dtype=float)

    if (
        domain.shape != (2, 2)
        or not np.isfinite(domain).all()
        or (domain[1] <= domain[0]).any()
        or len(grid_hw) != 2
        or min(grid_hw) < 2
    ):
        raise ValueError("A finite rectangular chart domain and lattice are required")

    y, x = np.meshgrid(
        np.linspace(domain[0, 1], domain[1, 1], grid_hw[0]),
        np.linspace(domain[0, 0], domain[1, 0], grid_hw[1]),
        indexing="ij",
    )
    return np.stack((x, y), axis=-1)


def interpolation_basis(points, domain, grid_hw):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    domain = np.asarray(domain, dtype=float)
    rows, columns = grid_hw
    fractional = (points - domain[0]) / (domain[1] - domain[0])

    if (
        not np.isfinite(fractional).all()
        or (fractional < -1e-8).any()
        or (fractional > 1.00000001).any()
    ):
        raise ValueError("An incidence observation lies outside its source chart")

    coordinates = np.clip(fractional, 0, 1) * [columns - 1, rows - 1]
    lower = np.floor(coordinates).astype(int)
    lower = np.minimum(lower, [columns - 2, rows - 2])
    fraction = coordinates - lower
    basis = np.zeros((len(points), rows * columns))

    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        column = lower[:, 0] + dx
        row = lower[:, 1] + dy
        wx = fraction[:, 0] if dx else 1 - fraction[:, 0]
        wy = fraction[:, 1] if dy else 1 - fraction[:, 1]
        basis[np.arange(len(points)), row * columns + column] += wx * wy

    return basis


def solve_axis(boundary, traces, domain, grid_hw, axis):
    node_count = int(np.prod(grid_hw))
    selected = [trace for trace in traces if trace.axis == axis]
    unknowns = node_count + len(selected)
    rows = []
    targets = []
    weights = []
    robust_rows = []

    def add(basis, target, weight, *, line=None, robust=False):
        block = np.zeros((len(basis), unknowns))
        block[:, :node_count] = basis

        if line is not None:
            block[:, node_count + line] = -1

        rows.append(block)
        targets.append(np.broadcast_to(target, len(basis)))
        weights.append(np.full(len(basis), weight))
        robust_rows.append(np.full(len(basis), robust))

    for side, curve in enumerate(boundary):
        constrained_axis = 1 - side % 2
        value = 0.0 if side in (0, 3) else 1.0

        if constrained_axis == axis:
            # Pixel contour corners cannot resolve separate edge normals reliably.
            # The corner anchors below constrain those neighborhoods directly.
            interior = curve[2:-2] if len(curve) > 8 else curve
            add(interpolation_basis(interior, domain, grid_hw), value, 12.0)

    corner_points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    add(
        interpolation_basis(corner_points, domain, grid_hw),
        corner_points[:, axis],
        100.0,
    )

    for index, trace in enumerate(selected):
        add(
            interpolation_basis(trace.points, domain, grid_hw),
            0.0,
            1.0,
            line=index,
            robust=True,
        )

    rows_count, columns_count = grid_hw
    laplacians = []

    for row in range(1, rows_count - 1):
        for column in range(1, columns_count - 1):
            basis = np.zeros(node_count)
            center = row * columns_count + column
            basis[center] = -4
            basis[
                [center - 1, center + 1, center - columns_count, center + columns_count]
            ] = 1
            laplacians.append(basis)

    add(np.stack(laplacians), 0.0, 0.18)
    identity = chart_nodes(domain, grid_hw)[..., axis].ravel()
    gradients = []
    gradient_targets = []

    # First differences control free tangential/exterior modes of the chart.
    for row in range(rows_count):
        for column in range(columns_count):
            center = row * columns_count + column

            for neighbor in (
                center + 1 if column + 1 < columns_count else None,
                center + columns_count if row + 1 < rows_count else None,
            ):
                if neighbor is None:
                    continue

                difference = np.zeros(node_count)
                difference[center], difference[neighbor] = -1, 1
                gradients.append(difference)
                gradient_targets.append(identity[neighbor] - identity[center])

    add(np.stack(gradients), np.asarray(gradient_targets), 0.15)
    add(np.eye(node_count), identity, 0.003)
    matrix = np.concatenate(rows)
    target = np.concatenate(targets)
    base_weights = np.concatenate(weights)
    is_robust = np.concatenate(robust_rows)
    robust_weights = np.ones(len(matrix))

    for _ in range(4):
        weighted = base_weights * robust_weights
        coefficients, _, _, _ = lstsq(
            matrix * weighted[:, None],
            target * weighted,
            cond=1e-9,
            lapack_driver="gelsy",
        )
        residual = matrix @ coefficients - target
        robust_weights[is_robust] = np.sqrt(
            np.minimum(1.0, 0.003 / np.maximum(np.abs(residual[is_robust]), 1e-12))
        )

    return coefficients[:node_count].reshape(grid_hw), coefficients[node_count:]


def solve_incidence(boundary, traces, domain, *, grid_hw=(21, 17)):
    fields = []
    levels = []

    for axis in (0, 1):
        field, line_levels = solve_axis(boundary, traces, domain, grid_hw, axis)
        fields.append(field)
        levels.append(line_levels.tolist())

    field = np.stack(fields, axis=-1)

    if not np.isfinite(field).all():
        raise ValueError(
            "Incidence chart reconstruction produced non-finite coordinates"
        )

    return field, {"free_line_levels_by_axis": levels, "chart_grid_hw": list(grid_hw)}


def field_values_jacobian(field, domain, points):
    points = np.asarray(points, dtype=float)
    rows, columns = field.shape[:2]
    scale = np.array([columns - 1, rows - 1]) / (domain[1] - domain[0])
    coordinates = (points - domain[0]) * scale

    if (coordinates < -1e-8).any() or (
        coordinates > [columns - 1 + 1e-8, rows - 1 + 1e-8]
    ).any():
        raise ValueError("Inverse incidence queries left the inferred source chart")

    coordinates = np.clip(coordinates, 0, [columns - 1, rows - 1])
    lower = np.minimum(np.floor(coordinates).astype(int), [columns - 2, rows - 2])
    fraction = coordinates - lower
    x, y = lower[:, 0], lower[:, 1]
    tx, ty = fraction[:, :1], fraction[:, 1:]
    a, b = field[y, x], field[y, x + 1]
    c, d = field[y + 1, x], field[y + 1, x + 1]
    top = a * (1 - tx) + b * tx
    bottom = c * (1 - tx) + d * tx
    values = top * (1 - ty) + bottom * ty
    derivative_x = ((b - a) * (1 - ty) + (d - c) * ty) * scale[0]
    derivative_y = (bottom - top) * scale[1]
    return values, np.stack((derivative_x, derivative_y), axis=-1)


def invert_incidence(field, domain, *, output_hw=(89, 61)):
    target = chart_nodes(np.array([[0, 0], [1, 1]], dtype=float), output_hw).reshape(
        -1, 2
    )
    points = target.copy()

    for _ in range(40):
        values, jacobians = field_values_jacobian(field, domain, points)
        residual = values - target
        maximum = float(np.linalg.norm(residual, axis=-1).max())

        if maximum < 1e-6:
            break

        if (np.linalg.det(jacobians) <= 1e-7).any():
            raise ValueError("The reconstructed incidence chart contains a foldover")

        update = np.linalg.solve(jacobians, residual[..., None])[..., 0]
        update *= np.minimum(
            1, 0.08 / np.maximum(np.linalg.norm(update, axis=-1), 1e-12)
        )[:, None]
        accepted = False

        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = points - damping * update

            try:
                next_values, _ = field_values_jacobian(field, domain, candidate)
            except ValueError:
                continue

            next_maximum = float(np.linalg.norm(next_values - target, axis=-1).max())

            if next_maximum < maximum:
                points = candidate
                accepted = True
                break

        if not accepted:
            raise ValueError(
                "The incidence inverse could not preserve full-page support"
            )

    values, jacobians = field_values_jacobian(field, domain, points)
    residual = float(np.linalg.norm(values - target, axis=-1).max())

    if residual >= 1e-5 or (np.linalg.det(jacobians) <= 1e-7).any():
        raise ValueError(
            "The incidence inverse did not recover the complete paper domain"
        )

    return points.reshape(*output_hw, 2), residual
