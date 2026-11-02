"""Weight-free, affine-invariant half-turn symmetry of individual ink contours."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class SymmetryObject:
    source_contour_xy: np.ndarray
    source_center_xy: np.ndarray
    source_radius_px: float
    source_symmetry_error: float


def half_turn_error(points):
    """Measure central-symmetry mismatch in the contour's covariance metric.

    Whitening removes arbitrary affine pose, so this score constrains nonlinear
    distortion only. It cannot recover page aspect or a global projective map.
    Neither a circular outline nor a known character identity is assumed.
    """
    points = np.asarray(points, dtype=np.float64)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not 8 <= len(points) <= 4096
        or not np.isfinite(points).all()
    ):
        raise ValueError("A symmetry contour requires 8 to 4096 finite 2D points")

    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / len(points)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    if eigenvalues[0] <= 0 or eigenvalues[-1] / eigenvalues[0] > 1e8:
        raise ValueError(
            "Collapsed or effectively one-dimensional contours are unsupported"
        )

    normalized = centered @ (eigenvectors / np.sqrt(eigenvalues))
    distances = cKDTree(normalized).query(-normalized)[0]
    return float(np.sqrt(np.mean(distances**2) / 2))


def select_symmetry_objects(photo, *, page_mask=None, maximum_objects=64):
    """Select single-object candidates using source RGB and optional RGB mask.

    Selection never uses a rectification, text template, repeated-object match,
    geometry annotation or learned model. All returned source points are frozen
    across candidate geometric transformations.
    """
    image = as_float_image(photo, copy=False)

    if type(maximum_objects) is not int or not 1 <= maximum_objects <= 256:
        raise ValueError("The object count must be an integer between 1 and 256")

    if page_mask is not None:
        page_mask = np.asarray(page_mask)

        if page_mask.shape != image.shape[:2] or not np.isfinite(page_mask).all():
            raise ValueError("The RGB-predicted page mask must match the photograph")

    gray = cv2.cvtColor(np.rint(image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9
    )
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    candidates = []

    for component in range(1, count):
        left, top, width, height, area = statistics[component]

        if (
            min(width, height) < 5
            or max(width, height) > min(300, min(image.shape[:2]) // 3)
            or min(width, height) / max(width, height) < 0.15
            or not 16 <= area <= 20000
            or left == 0
            or top == 0
            or left + width >= image.shape[1]
            or top + height >= image.shape[0]
        ):
            continue

        component_mask = labels[top : top + height, left : left + width] == component

        if page_mask is not None:
            selected = page_mask[top : top + height, left : left + width][
                component_mask
            ]

            if np.mean(selected >= 0.5) < 0.98:
                continue

        contours, _ = cv2.findContours(
            component_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )

        if len(contours) != 1 or len(contours[0]) < 16:
            continue

        contour = contours[0][:, 0].astype(float) + [left, top]
        indices = np.linspace(0, len(contour), min(160, len(contour)), endpoint=False)
        contour = contour[indices.astype(int)]

        try:
            score = half_turn_error(contour)
        except ValueError:
            continue

        if score > 0.20:
            continue

        center = contour.mean(axis=0)
        radius = float(np.sqrt(np.mean(np.sum((contour - center) ** 2, axis=-1))))
        candidates.append(SymmetryObject(contour, center, radius, score))

    # Large symmetric objects provide a longer baseline for nonlinear changes.
    # This ranking is frozen in source space before any candidate chart is seen.
    candidates.sort(
        key=lambda item: item.source_radius_px * (1 - item.source_symmetry_error),
        reverse=True,
    )
    return candidates[:maximum_objects]


def score_transferred_objects(objects, transfer):
    """Keep unsupported objects explicit instead of replacing missing contours."""
    if not objects:
        return np.empty(0), np.empty(0, dtype=bool)

    sizes = [len(item.source_contour_xy) for item in objects]
    queries = np.concatenate([item.source_contour_xy for item in objects])
    mapped, mapped_support = transfer(queries)
    offsets = np.r_[0, np.cumsum(sizes)]
    scores = []
    support = []

    for left, right in zip(offsets[:-1], offsets[1:]):
        points = mapped[left:right]
        inside = mapped_support[left:right]
        supported = bool(np.all(inside))
        error = None

        if supported:
            try:
                error = half_turn_error(points)
            except ValueError:
                supported = False

        scores.append(error)
        support.append(supported)

    return np.array([np.nan if score is None else score for score in scores]), np.array(
        support, dtype=bool
    )
