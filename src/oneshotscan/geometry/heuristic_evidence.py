"""Classical page contours and curved text traces from an RGB photograph."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.geometry.ribbon_geometry import StructuralTrace


@dataclass(frozen=True)
class PageEvidence:
    corners: np.ndarray
    sides: tuple[np.ndarray, ...]
    contour: np.ndarray
    mask: np.ndarray
    traces: tuple[StructuralTrace, ...]
    diagnostics: dict


def rgb_u8(photo):
    image = np.asarray(photo)

    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32:
        raise ValueError(
            "The scanner requires an RGB photograph at least 32px wide/high"
        )

    if image.dtype == np.uint8:
        return image

    if (
        not np.issubdtype(image.dtype, np.floating)
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.max() > 1
    ):
        raise ValueError("RGB pixels must be uint8 or finite floats in [0, 1]")

    return np.rint(image * 255).astype(np.uint8)


def _resize(photo, maximum_edge):
    height, width = photo.shape[:2]
    ratio = min(1.0, maximum_edge / max(height, width))
    output_hw = (max(32, round(height * ratio)), max(32, round(width * ratio)))
    image = cv2.resize(photo, output_hw[::-1], interpolation=cv2.INTER_AREA)
    scales = np.array([width / output_hw[1], height / output_hw[0]])
    return image, scales


def _native_points(points, scales):
    return (np.asarray(points, dtype=float) + 0.5) * scales - 0.5


def _contour_normals(contour):
    tangent = np.roll(contour, -2, axis=0) - np.roll(contour, 2, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)


def _profile_values(image, points, normals, offsets):
    query = points[:, None] + normals[:, None] * offsets[None, :, None]
    return cv2.remap(
        image,
        query[..., 0].astype(np.float32),
        query[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )


def _contrast_score(luminance, contour):
    contour = contour[
        np.linspace(0, len(contour) - 1, min(len(contour), 180)).astype(int)
    ]
    normal = _contour_normals(contour)
    values = _profile_values(luminance, contour, normal, np.array([-4.0, 4.0]))
    return float(np.median(np.abs(values[:, 1] - values[:, 0])))


def _page_contour(image):
    luminance = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0]
    blurred = cv2.GaussianBlur(luminance, (0, 0), 1.0)
    threshold, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = sorted(set([int(threshold), *range(70, 231, 20)]))
    radius = max(1, round(max(image.shape[:2]) / 400))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    candidates = []
    image_area = np.prod(image.shape[:2])

    for value in thresholds:
        binary = (blurred > value).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        for contour in contours:
            contour = contour[:, 0]
            area = cv2.contourArea(contour)
            fraction = area / image_area

            if not 0.08 <= fraction <= 0.94 or len(contour) < 40:
                continue

            border = (
                (contour[:, 0] < 2)
                | (contour[:, 0] >= image.shape[1] - 2)
                | (contour[:, 1] < 2)
                | (contour[:, 1] >= image.shape[0] - 2)
            )

            if border.mean() > 0.005:
                continue

            hull_area = cv2.contourArea(cv2.convexHull(contour))
            solidity = area / max(hull_area, 1)

            if solidity < 0.65:
                continue

            contrast = _contrast_score(
                blurred.astype(np.float32), contour.astype(float)
            )
            score = np.sqrt(fraction) * solidity * np.sqrt(0.1 + contrast / 32)
            candidates.append((score, contour, value, contrast))

    if not candidates:
        raise ValueError("No complete high-contrast page contour was found")

    score, contour, threshold, contrast = max(candidates, key=lambda item: item[0])

    if contrast < 4:
        raise ValueError("The page contour has insufficient local contrast")

    contour = contour.astype(np.float32)

    if cv2.contourArea(contour, oriented=True) < 0:
        contour = contour[::-1].copy()

    return contour, {
        "contour_candidate_count": len(candidates),
        "contrast_threshold": threshold,
        "boundary_contrast_luma": contrast,
        "boundary_selection_score": float(score),
    }


def _corner_indices(contour):
    perimeter = cv2.arcLength(contour, True)
    quadrilaterals = []

    for fraction in np.linspace(0.004, 0.065, 40):
        polygon = cv2.approxPolyDP(contour, perimeter * fraction, True)[:, 0]

        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            quadrilaterals.append(polygon)

    if quadrilaterals:
        quadrilateral = max(quadrilaterals, key=cv2.contourArea)
    else:
        quadrilateral = cv2.boxPoints(cv2.minAreaRect(contour))

    indices = np.array(
        [
            np.argmin(np.linalg.norm(contour - corner, axis=-1))
            for corner in quadrilateral
        ]
    )

    if len(np.unique(indices)) != 4:
        raise ValueError("Four distinct page corners could not be identified")

    indices.sort()
    first = int(np.argmin(contour[indices].sum(axis=-1)))
    return np.roll(indices, -first)


def _refine_contour(photo, contour, scale):
    lab = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), 0.7)
    normal = _contour_normals(contour)
    step = 0.25
    extent = max(2.0, float(scale) * 2.5)
    offsets = np.arange(-extent, extent + step, step)
    values = _profile_values(lab, contour, normal, offsets)
    derivative = np.linalg.norm(values[:, 2:] - values[:, :-2], axis=-1)
    inner_offsets = offsets[1:-1]
    proximity = 1 + 0.12 * (inner_offsets / max(scale, 1)) ** 2
    selected = np.argmax(derivative / proximity, axis=1)
    refined_offsets = inner_offsets[selected].copy()
    safe = (selected > 0) & (selected < derivative.shape[1] - 1)
    rows = np.flatnonzero(safe)
    peaks = selected[safe]
    left = derivative[rows, peaks - 1]
    center = derivative[rows, peaks]
    right = derivative[rows, peaks + 1]
    denominator = left - 2 * center + right
    correction = np.zeros_like(denominator)
    supported = np.abs(denominator) > 1e-6
    correction[supported] = (
        0.5 * (left[supported] - right[supported]) / denominator[supported]
    )
    refined_offsets[safe] += np.clip(correction, -0.5, 0.5) * step
    return contour + normal * refined_offsets[:, None]


def _refine_corners(contour, indices, scale):
    refined = contour.copy()
    radius = max(12.0, 8 * scale)

    for index in indices:
        lines = []

        for direction in (-1, 1):
            offsets = np.arange(1, min(40, len(contour) // 8)) * direction
            points = contour[(index + offsets) % len(contour)]
            distance = np.linalg.norm(points - contour[index], axis=-1)
            points = points[(distance >= 2 * scale) & (distance <= radius)]

            if len(points) < 3:
                break

            center = points.mean(axis=0)
            _, _, basis = np.linalg.svd(points - center, full_matrices=False)
            lines.append((center, basis[0]))

        if len(lines) != 2:
            continue

        first, second = lines
        design = np.column_stack((first[1], -second[1]))

        if abs(np.linalg.det(design)) < 0.15:
            continue

        parameters = np.linalg.solve(design, second[0] - first[0])
        intersection = first[0] + parameters[0] * first[1]

        if np.linalg.norm(intersection - contour[index]) <= radius:
            refined[index] = intersection

    return refined


def _split_sides(contour, indices):
    doubled = np.concatenate((contour, contour))
    sides = []

    for index in range(4):
        start = int(indices[index])
        stop = int(indices[(index + 1) % 4])

        if stop <= start:
            stop += len(contour)

        sides.append(doubled[start : stop + 1])

    return tuple(sides)


def _component_points(image, mask, corners):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 12
    )
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    binary[inner == 0] = 0
    count, _, statistics, _ = cv2.connectedComponentsWithStats(binary, 8)
    records = []

    for index in range(1, count):
        x, y, width, height, area = statistics[index]

        if (
            not 3 <= height <= image.shape[0] * 0.055
            or not 2 <= width <= image.shape[1] * 0.06
            or area < 7
            or width / height > 4
            or not 0.08 <= area / (width * height) <= 0.9
        ):
            continue

        records.append((x + width / 2, y + height * 0.85, width, height))

    if len(records) < 6:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    records = np.asarray(records, dtype=float)
    width = (
        np.linalg.norm(corners[1] - corners[0])
        + np.linalg.norm(corners[2] - corners[3])
    ) / 2
    height = (
        np.linalg.norm(corners[3] - corners[0])
        + np.linalg.norm(corners[2] - corners[1])
    ) / 2
    rectangle = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
    )
    homography = cv2.getPerspectiveTransform(corners.astype(np.float32), rectangle)
    positions = cv2.perspectiveTransform(records[None, :, :2], homography)[0]
    offsets = records[:, :2] - np.column_stack((np.zeros(len(records)), records[:, 3]))
    upper = cv2.perspectiveTransform(offsets[None], homography)[0]
    heights = np.maximum(2.0, np.linalg.norm(positions - upper, axis=-1))
    return records[:, :2], positions, heights


def _trace_chains(positions, heights):
    tree = cKDTree(positions)
    _, neighbors = tree.query(positions, k=min(24, len(positions)))
    edges = []

    for left, candidates in enumerate(neighbors):
        for right in np.atleast_1d(candidates):
            dx, dy = positions[right] - positions[left]
            height = (heights[left] + heights[right]) / 2
            ratio = heights[right] / heights[left]

            if (
                dx <= 0.2 * height
                or dx > 7 * height
                or abs(dy) > 0.55 * height + 0.18 * dx
                or not 0.5 < ratio < 2
            ):
                continue

            score = abs(dy) / height + 0.12 * dx / height + 0.3 * abs(np.log(ratio))
            edges.append((score, left, int(right)))

    successors = np.full(len(positions), -1, dtype=int)
    predecessors = np.full(len(positions), -1, dtype=int)

    for _, left, right in sorted(edges):
        if successors[left] < 0 and predecessors[right] < 0:
            successors[left] = right
            predecessors[right] = left

    chains = []

    for start in np.flatnonzero(predecessors < 0):
        chain = [int(start)]

        while successors[chain[-1]] >= 0:
            chain.append(int(successors[chain[-1]]))

        if len(chain) >= 6:
            chains.append(np.asarray(chain))

    return chains


def _text_traces(image, mask, corners, scales):
    source, positions, heights = _component_points(image, mask, corners)

    if not len(source):
        return (), {"text_components": 0, "structural_traces": 0}

    page_width = max(np.ptp(positions[:, 0]), 1)
    traces = []

    for chain in _trace_chains(positions, heights):
        span = np.ptp(positions[chain, 0]) / page_width
        height_variation = float(np.std(np.log(heights[chain])))

        if span < 0.12 or height_variation > 0.55:
            continue

        score = min(1, len(chain) / 18) * min(1, span / 0.55)
        score *= float(np.exp(-2 * height_variation))
        traces.append(
            StructuralTrace(_native_points(source[chain], scales), max(0.05, score))
        )

    traces.sort(key=lambda trace: -trace.score)
    return tuple(traces[:48]), {
        "text_components": len(source),
        "structural_traces": min(48, len(traces)),
        "trace_points": sum(len(trace.xy) for trace in traces[:48]),
        "trace_score_definition": "component count, page span and height consistency",
    }


def extract_page_evidence(photo, *, maximum_edge=1400):
    """Find the complete page and score image-space traces without learned weights."""
    photo = rgb_u8(photo)

    if not isinstance(maximum_edge, int) or maximum_edge < 128:
        raise ValueError("Feature extraction needs an integer maximum edge >=128")

    image, scales = _resize(photo, maximum_edge)
    contour, diagnostics = _page_contour(image)
    indices = _corner_indices(contour)
    selected = np.unique(
        np.r_[
            np.linspace(0, len(contour) - 1, min(700, len(contour))).astype(int),
            indices,
        ]
    )
    corner_indices = np.searchsorted(selected, indices)
    native = _native_points(contour[selected], scales)
    native = _refine_contour(photo, native, float(scales.max()))
    native = _refine_corners(native, corner_indices, float(scales.max()))
    corners = native[corner_indices]
    sides = _split_sides(native, corner_indices)
    mask = np.zeros(photo.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(native).astype(np.int32)], 1)
    small_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(small_mask, [contour.astype(np.int32)], 1)
    small_corners = (corners + 0.5) / scales - 0.5
    traces, trace_diagnostics = _text_traces(image, small_mask, small_corners, scales)
    diagnostics.update(trace_diagnostics)
    diagnostics.update(
        {
            "feature_hw": list(image.shape[:2]),
            "native_hw": list(photo.shape[:2]),
            "contour_samples": len(native),
            "page_fraction": float(mask.mean()),
            "uses_learned_weights": False,
            "boundary_refinement": "subpixel Lab contrast peak along contour normals",
        }
    )
    return PageEvidence(corners, sides, native, mask.astype(bool), traces, diagnostics)
