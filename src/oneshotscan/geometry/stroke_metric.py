"""Untrained opposite-edge width observations from a single RGB photograph."""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class StrokeRays:
    start_xy: np.ndarray
    end_xy: np.ndarray
    confidence: np.ndarray
    diagnostics: dict


def detect_stroke_rays(photo, *, maximum_width=28, maximum_rays=12000):
    """Pair opposing gradients across dark strokes, retaining measured locations."""
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Stroke observations require an RGB image")

    if not 3 <= maximum_width <= 128 or maximum_rays < 16:
        raise ValueError("Invalid ray search limits")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.6)
    gradient = np.stack(
        (
            cv2.Sobel(smooth, cv2.CV_32F, 1, 0),
            cv2.Sobel(smooth, cv2.CV_32F, 0, 1),
        ),
        axis=-1,
    )
    magnitude = np.linalg.norm(gradient, axis=-1)
    unit = gradient / np.maximum(magnitude[..., None], 1e-8)
    edges = cv2.Canny(np.rint(smooth * 255).astype(np.uint8), 40, 100) > 0
    edges &= magnitude > 0.12
    y, x = np.nonzero(edges)
    locations = np.column_stack((x, y)).astype(float)

    if len(locations) > maximum_rays:
        selected = np.linspace(0, len(locations) - 1, maximum_rays).astype(int)
        locations = locations[selected]
        y, x = y[selected], x[selected]

    start_gradient = unit[y, x]
    directions = -start_gradient
    active = np.ones(len(locations), dtype=bool)
    endpoints = np.zeros_like(locations)
    confidence = np.zeros(len(locations), dtype=float)
    height, width = gray.shape

    for distance in np.arange(1.5, maximum_width + 0.25, 0.5):
        candidate = np.rint(locations + distance * directions).astype(int)
        inside = (
            (candidate[:, 0] > 0)
            & (candidate[:, 0] < width - 1)
            & (candidate[:, 1] > 0)
            & (candidate[:, 1] < height - 1)
        )
        active &= inside
        indices = np.flatnonzero(active)

        if not len(indices):
            break

        point = candidate[indices]
        end_gradient = unit[point[:, 1], point[:, 0]]
        # A dark bar has opposing gradients on its two bright-facing edges.
        opposition = -np.sum(end_gradient * start_gradient[indices], axis=-1)
        hit = edges[point[:, 1], point[:, 0]] & (opposition > 0.85)
        found = indices[hit]
        endpoints[found] = candidate[found]
        confidence[found] = opposition[hit] * np.minimum(
            magnitude[y[found], x[found]],
            magnitude[candidate[found, 1], candidate[found, 0]],
        )
        active[found] = False

    keep = confidence > 0
    start = locations[keep]
    end = endpoints[keep]
    weight = confidence[keep]

    if len(start):
        first = start[:, 1] * width + start[:, 0]
        second = end[:, 1] * width + end[:, 0]
        keys = np.column_stack((np.minimum(first, second), np.maximum(first, second)))
        _, unique = np.unique(keys, axis=0, return_index=True)
        start, end, weight = start[unique], end[unique], weight[unique]

    return StrokeRays(
        start,
        end,
        weight,
        {
            "edge_seeds": int(len(locations)),
            "opposite_edge_rays": int(len(start)),
            "maximum_width_source_px": int(maximum_width),
            "assumption": (
                "dark, locally parallel, approximately equal-width printed strokes"
            ),
        },
    )
