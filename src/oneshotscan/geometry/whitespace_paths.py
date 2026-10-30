"""Contrast boundaries and ordered whitespace paths for copy-only scanning."""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class PageCurves:
    top: np.ndarray
    right: np.ndarray
    bottom: np.ndarray
    left: np.ndarray
    mask: np.ndarray

    def quarter_turn(self):
        return PageCurves(
            self.right,
            self.bottom[::-1],
            self.left,
            self.top[::-1],
            self.mask,
        )


def uniform_polyline(points, count):
    points = np.asarray(points, dtype=float)
    distances = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=-1).cumsum()]

    if len(points) < 2 or distances[-1] <= 0:
        raise ValueError("An observed page side has zero extent")

    positions = np.linspace(0, distances[-1], count)
    return np.column_stack(
        [np.interp(positions, distances, points[:, axis]) for axis in (0, 1)]
    )


def contrast_page(photo, *, maximum_edge=2000):
    source = as_float_image(photo, copy=False)

    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 64:
        raise ValueError("Whitespace scanning requires an RGB photograph >= 64 pixels")

    source_hw = source.shape[:2]
    scale = min(1.0, maximum_edge / max(source_hw))
    analysis_hw = tuple(max(32, round(size * scale)) for size in source_hw)
    image = cv2.resize(source, analysis_hw[::-1], interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2LAB)
    band = max(2, round(min(analysis_hw) * 0.02))
    frame = np.ones(analysis_hw, dtype=bool)
    frame[band:-band, band:-band] = False
    background = np.median(lab[frame], axis=0)
    distance = np.linalg.norm(lab - background, axis=-1)
    channels = (lab[..., 0], distance)
    candidates = []

    for channel in channels:
        low, high = np.quantile(channel, [0.01, 0.99])

        if high - low < 1:
            continue

        encoded = np.rint(np.clip((channel - low) / (high - low), 0, 1) * 255).astype(
            np.uint8
        )
        _, foreground = cv2.threshold(
            encoded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        foreground = cv2.morphologyEx(
            foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(
            foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )

        for raw in contours:
            contour = raw.reshape(-1, 2)
            fraction = cv2.contourArea(raw) / np.prod(analysis_hw)
            lower, upper = contour.min(axis=0), contour.max(axis=0)

            if (
                not 0.08 <= fraction <= 0.95
                or (lower <= 1).any()
                or (upper >= np.asarray(analysis_hw[::-1]) - 2).any()
            ):
                continue

            center = contour.mean(axis=0) / np.asarray(analysis_hw[::-1])
            score = fraction / (1 + np.linalg.norm(center - 0.5))
            candidates.append((score, contour))

    if not candidates:
        raise ValueError("RGB contrast did not isolate a complete page")

    _, contour = max(candidates, key=lambda candidate: candidate[0])
    native_scale = np.asarray(source_hw[::-1]) / np.asarray(analysis_hw[::-1])
    contour = (contour.astype(float) + 0.5) * native_scale - 0.5

    if cv2.contourArea(contour.astype(np.float32), oriented=True) < 0:
        contour = contour[::-1].copy()

    rectangle = cv2.boxPoints(cv2.minAreaRect(contour.astype(np.float32)))
    center = rectangle.mean(axis=0)
    angles = np.arctan2(rectangle[:, 1] - center[1], rectangle[:, 0] - center[0])
    rectangle = rectangle[np.argsort(angles)]
    rectangle = np.roll(rectangle, -int(np.argmin(rectangle.sum(axis=-1))), axis=0)
    indices = np.array(
        [np.linalg.norm(contour - corner, axis=-1).argmin() for corner in rectangle]
    )
    gaps = (np.roll(indices, -1) - indices) % len(contour)

    if len(set(indices.tolist())) != 4 or gaps.min() < 2 or gaps.sum() != len(contour):
        raise ValueError("The detected page lacks four ordered corner regions")

    curves = []

    for first, count in zip(indices, gaps, strict=True):
        points = contour[(first + np.arange(count + 1)) % len(contour)]
        curves.append(uniform_polyline(points, 256))

    mask = np.zeros(source_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
    return PageCurves(curves[0], curves[1], curves[2][::-1], curves[3][::-1], mask > 0)


def coons_sample(boundary, uv):
    uv = np.asarray(uv, dtype=float)

    if uv.shape[-1] != 2 or not np.isfinite(uv).all():
        raise ValueError("Boundary interpolation requires finite UV coordinates")

    if (uv < -1e-10).any() or (uv > 1 + 1e-10).any():
        raise ValueError("A page query lies outside the complete unit domain")

    u, v = np.clip(uv[..., 0], 0, 1), np.clip(uv[..., 1], 0, 1)

    def sample(curve, positions):
        parameter = np.linspace(0, 1, len(curve))
        return np.stack(
            [np.interp(positions, parameter, curve[:, axis]) for axis in (0, 1)],
            axis=-1,
        )

    top = sample(boundary.top, u)
    bottom = sample(boundary.bottom, u)
    left = sample(boundary.left, v)
    right = sample(boundary.right, v)
    corners = np.array(
        [boundary.top[0], boundary.top[-1], boundary.bottom[-1], boundary.bottom[0]]
    )
    u, v = u[..., None], v[..., None]
    bilinear = (
        (1 - u) * (1 - v) * corners[0]
        + u * (1 - v) * corners[1]
        + u * v * corners[2]
        + (1 - u) * v * corners[3]
    )
    return (1 - v) * top + v * bottom + (1 - u) * left + u * right - bilinear


def trace_corridor(cost, anchor_x, anchor_y, *, radius):
    cost = np.asarray(cost, dtype=float)
    height, width = cost.shape

    if (
        not np.isfinite(cost).all()
        or not 0 <= anchor_x < width
        or not 0 <= anchor_y < height
        or radius < 1
    ):
        raise ValueError(
            "A corridor requires a finite cost image and an interior anchor"
        )

    lower = max(0, anchor_y - radius)
    upper = min(height, anchor_y + radius + 1)
    prior = 0.04 * ((np.arange(height) - anchor_y) / radius) ** 2
    steps = np.arange(-2, 3)
    path = np.full(width, anchor_y, dtype=float)

    for direction in (-1, 1):
        columns = list(
            range(anchor_x + direction, width if direction > 0 else -1, direction)
        )

        if not columns:
            continue

        previous = np.full(height, np.inf)
        previous[anchor_y] = cost[anchor_y, anchor_x]
        history = np.zeros((len(columns), height), dtype=np.int8)

        for position, column in enumerate(columns):
            padded = np.pad(previous, (2, 2), constant_values=np.inf)
            options = np.stack(
                [
                    padded[2 - step : 2 - step + height] + 0.015 * step**2
                    for step in steps
                ]
            )
            choice = np.argmin(options, axis=0)
            history[position] = steps[choice]
            current = options[choice, np.arange(height)] + cost[:, column] + prior
            current[:lower] = np.inf
            current[upper:] = np.inf
            previous = current

        ordinate = int(np.argmin(previous))

        for position in range(len(columns) - 1, -1, -1):
            path[columns[position]] = ordinate
            ordinate -= int(history[position, ordinate])

    return cv2.GaussianBlur(path[None], (0, 0), 1.2)[0]


def detect_corridors(chart, *, maximum_candidates=24):
    chart = as_float_image(chart, copy=False)
    height, width = chart.shape[:2]
    gray = cv2.cvtColor(np.rint(chart * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ink = (
        cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8
        )
        > 0
    )
    distance = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 3)
    cost = 6 * ink.astype(float) + 1 / (1 + distance.astype(float))
    seeds = []
    stripe_half = max(2, width // 40)

    for fraction in (0.25, 0.5, 0.75):
        anchor_x = round((width - 1) * fraction)
        stripe = ink[:, max(0, anchor_x - stripe_half) : anchor_x + stripe_half + 1]
        activity = stripe.mean(axis=1).astype(np.float32)
        activity = cv2.GaussianBlur(activity[:, None], (0, 0), 1.0)[:, 0]
        active = activity > max(0.02, float(np.quantile(activity, 0.85)) * 0.25)
        transitions = np.diff(np.r_[False, active, False].astype(int))
        starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(
            transitions == -1
        )

        for last, first in zip(stops[:-1], starts[1:], strict=True):
            gap = first - last

            if not 3 <= gap <= 0.15 * height:
                continue

            anchor_y = (int(last) + int(first)) // 2
            support = float(activity[max(0, last - 4) : last + 1].max())
            support += float(activity[first : min(height, first + 5)].max())
            seeds.append((support, anchor_x, anchor_y, max(8, round(3 * gap))))

    seeds.sort(reverse=True)
    records = []
    candidates = []
    columns = np.arange(width)
    neighbor_radius = max(5, min(40, height // 10))

    for _, anchor_x, anchor_y, radius in seeds[:maximum_candidates]:
        path = trace_corridor(cost, anchor_x, anchor_y, radius=min(radius, height // 4))
        rows = np.clip(np.rint(path).astype(int), 0, height - 1)
        crossings = float(ink[rows, columns].mean())
        above = np.zeros(width, dtype=bool)
        below = np.zeros(width, dtype=bool)

        for offset in range(2, neighbor_radius + 1):
            above |= ink[np.maximum(rows - offset, 0), columns]
            below |= ink[np.minimum(rows + offset, height - 1), columns]

        neighbor_support = float((above & below).mean())
        curvature = float(np.abs(np.diff(path, n=2)).mean())
        score = neighbor_support * (1 - crossings) * np.exp(-2 * curvature)
        reason = None

        if crossings > 0.05 or neighbor_support < 0.2:
            reason = "insufficient paired ink support or excessive ink crossings"
        elif path.min() < 1 or path.max() > height - 2:
            reason = "the path reaches the page-normalization boundary"

        record = {
            "anchor_xy": [anchor_x, anchor_y],
            "score": float(score),
            "ink_crossing_fraction": crossings,
            "paired_ink_support_fraction": neighbor_support,
            "mean_absolute_second_difference": curvature,
            "selected": False,
            "rejection_reason": reason,
        }
        records.append(record)

        if reason is None:
            candidates.append((score, path, record))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = []

    for _, path, record in candidates:
        crossing = any(
            not ((path - other >= 2).all() or (other - path >= 2).all())
            for other in selected
        )

        if crossing:
            record["rejection_reason"] = "duplicate or crossing ordered corridor"
            continue

        selected.append(path)
        record["selected"] = True

    selected.sort(key=lambda path: float(np.median(path)))
    return tuple(selected), records, ink


def scanline_geometry(boundary, paths, chart_hw, *, output_hw=(89, 61)):
    chart_height, chart_width = chart_hw
    chart_u = np.linspace(0, 1, chart_width)
    ordinates = np.stack(
        (
            np.zeros(chart_width),
            *[path / (chart_height - 1) for path in paths],
            np.ones(chart_width),
        )
    )

    if (np.diff(ordinates, axis=0) <= 0).any():
        raise ValueError("Selected whitespace corridors do not preserve their ordering")

    observed = np.stack(
        [coons_sample(boundary, np.column_stack((chart_u, path))) for path in ordinates]
    )
    gaps = np.median(np.linalg.norm(np.diff(observed, axis=0), axis=-1), axis=1)

    if (gaps <= 0).any():
        raise ValueError("Observed scanline gaps have zero extent")

    levels = np.r_[0, np.cumsum(gaps)]
    levels /= levels[-1]
    source_arcs = [
        np.r_[0, np.linalg.norm(np.diff(curve, axis=0), axis=-1).cumsum()]
        for curve in observed
    ]
    output_u = np.linspace(0, 1, output_hw[1])
    output_v = np.linspace(0, 1, output_hw[0])
    inverse_parameters = []

    for arc in source_arcs:
        if arc[-1] <= 0 or (np.diff(arc) <= 1e-10).any():
            raise ValueError("An observed scanline has degenerate source arc length")

        inverse_parameters.append(np.interp(output_u, arc / arc[-1], chart_u))

    inverse_parameters = np.stack(inverse_parameters)
    query_u = np.stack(
        [
            np.interp(output_v, levels, inverse_parameters[:, column])
            for column in range(len(output_u))
        ],
        axis=1,
    )
    query_v = np.zeros_like(query_u)

    for row, value in enumerate(output_v):
        lower = int(
            np.clip(
                np.searchsorted(levels, value, side="right") - 1, 0, len(levels) - 2
            )
        )
        fraction = (value - levels[lower]) / (levels[lower + 1] - levels[lower])
        first = np.interp(query_u[row], chart_u, ordinates[lower])
        last = np.interp(query_u[row], chart_u, ordinates[lower + 1])
        query_v[row] = first * (1 - fraction) + last * fraction

    grid = coons_sample(boundary, np.stack((query_u, query_v), axis=-1))
    ratio = float(np.median([arc[-1] for arc in source_arcs]) / np.sum(gaps))
    cues = observed[1:-1, :: max(1, chart_width // 40)].reshape(-1, 2)
    return grid, ratio, cues, levels
