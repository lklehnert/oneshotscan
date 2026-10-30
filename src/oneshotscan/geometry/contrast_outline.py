"""Untrained RGB contrast contours and complete-page source meshes.

This detector scores connected contrast regions against the photo border. Its
four corners are selected on the detected contour; all four curved boundary
chains are retained when constructing the source mesh. It assumes a separable,
fully visible page and can confuse a bright background object with paper.
"""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from oneshotscan.geometry.resample import as_float_image, bilinear_samples


@dataclass(frozen=True)
class ContrastOutline:
    contour_xy: np.ndarray
    corner_indices: np.ndarray
    mask: np.ndarray
    diagnostics: dict


def _area(points):
    following = np.roll(points, -1, axis=-2)
    return 0.5 * (
        points[..., 0] * following[..., 1] - points[..., 1] * following[..., 0]
    ).sum(axis=-1)


def _perimeter(points):
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=-1).sum()


def _clean_region(binary):
    radius = max(1, round(min(binary.shape) / 350))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return binary_fill_holes(closed > 0).astype(np.uint8)


def _candidate_regions(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)
    width = max(2, round(min(gray.shape) * 0.015))
    border = np.concatenate(
        (
            image[:width].reshape(-1, 3),
            image[-width:].reshape(-1, 3),
            image[:, :width].reshape(-1, 3),
            image[:, -width:].reshape(-1, 3),
        )
    )
    background = np.median(border, axis=0)
    difference = np.linalg.norm(image - background, axis=-1) / np.sqrt(3)
    gray_u8 = np.rint(blurred * 255).astype(np.uint8)
    _, light = cv2.threshold(gray_u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    difference_u8 = np.rint(np.clip(difference, 0, 1) * 255).astype(np.uint8)
    _, separate = cv2.threshold(
        difference_u8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    border_brightness = float(background @ [0.299, 0.587, 0.114])
    bright = blurred > np.clip(border_brightness + 0.12, 0.15, 0.88)
    return (light, separate, bright), background


def _score_region(contour, image, background):
    area = abs(float(cv2.contourArea(contour)))
    fraction = area / np.prod(image.shape[:2])

    if not 0.01 <= fraction <= 0.985 or len(contour) < 12:
        return None

    height, width = image.shape[:2]
    points = contour[:, 0]
    touching = (
        (points[:, 0] <= 0)
        | (points[:, 1] <= 0)
        | (points[:, 0] >= width - 1)
        | (points[:, 1] >= height - 1)
    )

    if touching.mean() > 0.025:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, thickness=cv2.FILLED)
    interior = cv2.erode(mask, np.ones((7, 7), dtype=np.uint8)) > 0

    if not interior.any():
        return None

    color = np.median(image[interior][::4], axis=0)
    contrast = float(np.linalg.norm(color - background) / np.sqrt(3))
    hull_area = abs(float(cv2.contourArea(cv2.convexHull(contour))))
    convexity = area / max(hull_area, 1)
    brightness = float(color.mean())
    score = np.sqrt(fraction) * (contrast + 0.03) * min(1, convexity / 0.7)
    score *= 0.6 + 0.4 * brightness
    record = {
        "score": float(score),
        "area_fraction": float(fraction),
        "border_color_contrast": contrast,
        "convexity": float(convexity),
        "boundary_touching_frame_fraction": float(touching.mean()),
    }
    return mask.astype(bool), record


def _corner_indices(contour):
    count = len(contour)
    perimeter = _perimeter(contour)
    polygon = cv2.approxPolyDP(
        contour.astype(np.float32)[:, None], 0.006 * perimeter, True
    )[:, 0]
    distances = np.linalg.norm(polygon[:, None] - contour[None], axis=-1)
    candidates = np.unique(distances.argmin(axis=1))

    if len(candidates) > 28:
        positions = np.linspace(0, len(candidates) - 1, 28).round().astype(int)
        candidates = candidates[positions]

    if len(candidates) < 4:
        raise ValueError("The contrast contour has fewer than four distinct corners")

    options = np.asarray(list(combinations(candidates.tolist(), 4)), dtype=np.int64)
    points = contour[options]
    area = _area(points)
    gaps = np.diff(np.concatenate((options, options[:, :1] + count), axis=1), axis=1)
    separated = gaps.min(axis=1) >= max(2, round(count * 0.01))
    edges = np.roll(points, -1, axis=1) - points
    cross = (
        edges[..., 0] * np.roll(edges, -1, axis=1)[..., 1]
        - edges[..., 1] * np.roll(edges, -1, axis=1)[..., 0]
    )
    convex = (cross > 1e-6).all(axis=1)
    score = np.where(separated & convex, area, -np.inf)

    if not np.isfinite(score).any():
        raise ValueError(
            "No separated, positively oriented page-corner hypothesis exists"
        )

    return options[int(np.argmax(score))]


def _refine_contour(image, contour):
    span = max(2, min(7, len(contour) // 200))
    tangent = np.roll(contour, -span, axis=0) - np.roll(contour, span, axis=0)
    normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    offsets = np.linspace(-3, 3, 25)
    locations = contour[:, None] + normal[:, None] * offsets[None, :, None]
    colors, supported = bilinear_samples(image, locations.reshape(-1, 2))
    colors = colors.reshape(len(contour), len(offsets), 3)
    supported = supported.reshape(len(contour), len(offsets))
    differences = np.linalg.norm(np.diff(colors, axis=1), axis=-1)
    interval_supported = supported[:, 1:] & supported[:, :-1]
    differences = np.where(interval_supported, differences, -np.inf)
    best = differences.argmax(axis=1)
    peak = differences[np.arange(len(contour)), best]
    has_edge = np.isfinite(peak) & (peak > 1e-5)
    centers = (offsets[1:] + offsets[:-1]) / 2
    interval = np.arange(len(centers))[None]
    plateau = interval_supported & (differences >= peak[:, None] * 0.99)
    lower = (
        np.where(~plateau & (interval < best[:, None]), interval, -1).max(axis=1) + 1
    )
    upper = (
        np.where(~plateau & (interval > best[:, None]), interval, len(centers)).min(
            axis=1
        )
        - 1
    )
    selected = plateau & (interval >= lower[:, None]) & (interval <= upper[:, None])
    weights = np.where(selected & np.isfinite(differences), differences, 0)
    displacement = (weights * centers).sum(axis=1) / np.maximum(
        weights.sum(axis=1), 1e-12
    )
    displacement = np.where(has_edge, displacement, 0)
    refined = contour + displacement[:, None] * normal
    diagnostics = {
        "refinement_search_half_width_source_px": 3.0,
        "refinement_displacement_abs_p95_source_px": float(
            np.quantile(np.abs(displacement), 0.95)
        ),
        "refinement_supported_fraction": float(has_edge.mean()),
    }
    return refined, diagnostics


def outline_from_foreground(photo, foreground):
    """Convert an internally predicted foreground to a contour for metric solving."""
    image = as_float_image(photo, copy=False)
    foreground = np.asarray(foreground)

    if image.ndim != 3 or image.shape[-1] != 3 or foreground.shape != image.shape[:2]:
        raise ValueError(
            "An outline requires RGB and a foreground in the same source frame"
        )

    if not np.isfinite(foreground).all():
        raise ValueError("Foreground predictions must be finite")

    binary = _clean_region(foreground >= 0.5)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        raise ValueError("The predicted foreground has no page contour")

    contour = max(contours, key=cv2.contourArea)[:, 0].astype(float)

    if len(contour) < 12 or abs(_area(contour)) < 16:
        raise ValueError("The predicted page contour is degenerate")

    height, width = image.shape[:2]
    touching = (
        (contour[:, 0] <= 0)
        | (contour[:, 1] <= 0)
        | (contour[:, 0] >= width - 1)
        | (contour[:, 1] >= height - 1)
    )

    if touching.mean() > 0.025:
        raise ValueError("The predicted page contour is truncated by the source frame")

    if _area(contour) < 0:
        contour = contour[::-1].copy()

    corners = _corner_indices(contour)
    first = int(np.argmin(contour[corners].sum(axis=-1)))
    origin = int(corners[first])
    contour = np.roll(contour, -origin, axis=0)
    corners = np.sort((corners - origin) % len(contour))
    refined, refinement = _refine_contour(image, contour)
    height, width = image.shape[:2]

    if (
        (refined < 0).any()
        or (refined[:, 0] > width - 1).any()
        or (refined[:, 1] > height - 1).any()
    ):
        raise ValueError(
            "The refined page boundary leaves the visible source photograph"
        )

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(refined).astype(np.int32)], 1)
    diagnostics = {
        "contour_points": len(contour),
        "corners_source_xy": refined[corners].tolist(),
        "corner_selection": "maximum-area separated convex contour quadrilateral",
        "all_four_boundary_chains_retained": True,
        **refinement,
    }
    return ContrastOutline(refined, corners, mask.astype(bool), diagnostics)


def detect_contrast_outline(photo):
    """Find a page from RGB contrast only, without a trained segmentation model."""
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 32:
        raise ValueError("Contrast page detection requires RGB of at least 32 pixels")

    candidates, background = _candidate_regions(image)
    scored = []

    for candidate_index, candidate in enumerate(candidates):
        binary = _clean_region(candidate)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
            record = _score_region(contour, image, background)

            if record is not None:
                mask, diagnostics = record
                scored.append(
                    (
                        diagnostics["score"],
                        mask,
                        {"candidate": candidate_index, **diagnostics},
                    )
                )

    if not scored:
        raise ValueError("RGB contrast did not isolate a complete page candidate")

    _, mask, selected = max(scored, key=lambda item: item[0])
    outline = outline_from_foreground(image, mask)
    diagnostics = {
        **outline.diagnostics,
        "detector": "untrained border-color and brightness contrast regions",
        "scored_candidates": len(scored),
        "selected_region": selected,
        "learned_parameters": 0,
    }
    return ContrastOutline(
        outline.contour_xy, outline.corner_indices, outline.mask, diagnostics
    )


def _sample_chain(chain, count):
    distance = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1)))
    )

    if distance[-1] <= 1e-8:
        raise ValueError("A detected page side has zero arclength")

    positions = np.linspace(0, distance[-1], count)
    return np.stack(
        [np.interp(positions, distance, chain[:, component]) for component in range(2)],
        axis=-1,
    )


def complete_page_source_mesh(outline, grid_hw=(129, 97)):
    """Fill the four detected curved sides with a Coons patch; never crop a side."""
    if len(grid_hw) != 2 or any(
        type(size) is not int or not 3 <= size <= 513 for size in grid_hw
    ):
        raise ValueError("The source mesh needs two dimensions in 3..513")

    contour = outline.contour_xy
    corners = outline.corner_indices

    if len(corners) != 4 or corners[0] != 0 or (np.diff(corners) <= 0).any():
        raise ValueError(
            "The page contour needs four ordered corners starting at its origin"
        )

    height, width = grid_hw
    top = _sample_chain(contour[corners[0] : corners[1] + 1], width)
    right = _sample_chain(contour[corners[1] : corners[2] + 1], height)
    bottom = _sample_chain(contour[corners[2] : corners[3] + 1][::-1], width)
    left_chain = np.concatenate((contour[corners[3] :], contour[:1]), axis=0)[::-1]
    left = _sample_chain(left_chain, height)
    v, u = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    upper_left, upper_right, lower_right, lower_left = contour[corners]
    bilinear = (
        ((1 - u) * (1 - v))[..., None] * upper_left
        + (u * (1 - v))[..., None] * upper_right
        + (u * v)[..., None] * lower_right
        + ((1 - u) * v)[..., None] * lower_left
    )
    mesh = (
        (1 - v)[..., None] * top[None]
        + v[..., None] * bottom[None]
        + (1 - u)[..., None] * left[:, None]
        + u[..., None] * right[:, None]
        - bilinear
    )
    return mesh
