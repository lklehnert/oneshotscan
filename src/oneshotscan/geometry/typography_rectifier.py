"""Training-free page contrast, contour interpolation and fixed-font fitting."""

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from oneshotscan.geometry.glyph_support import track_glyph_boxes
from oneshotscan.geometry.glyph_templates import (
    glyph_boxes,
    glyph_distances,
    masks_at_boxes,
)
from oneshotscan.geometry.resample import as_float_image


DEFAULT_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
)


def _resample_line(points, count):
    distances = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=-1).cumsum()]

    if distances[-1] <= 0:
        raise ValueError("A detected page edge has no length")

    locations = np.linspace(0, distances[-1], count)
    return np.stack(
        [np.interp(locations, distances, points[:, axis]) for axis in range(2)], -1
    )


def _four_anchors(contour):
    hull = cv2.convexHull(contour.astype(np.float32)).reshape(-1, 2)
    perimeter = cv2.arcLength(hull, True)
    polygon = cv2.approxPolyDP(hull, 0.005 * perimeter, True).reshape(-1, 2)

    if len(polygon) < 4:
        raise ValueError("Page contrast did not identify four corner regions")

    while len(polygon) > 4:
        before = np.roll(polygon, 1, axis=0) - polygon
        after = np.roll(polygon, -1, axis=0) - polygon
        areas = np.abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0])
        polygon = np.delete(polygon, areas.argmin(), axis=0)

    indices = sorted(
        int(np.linalg.norm(contour - point, axis=-1).argmin()) for point in polygon
    )

    if len(set(indices)) != 4:
        raise ValueError("The detected page corner regions are not distinct")

    indices = np.asarray(indices)
    origin = int(np.argmin(contour[indices].sum(axis=-1)))
    return np.roll(indices, -origin)


def contour_lattice(contour, *, grid_hw=(89, 61)):
    contour = np.asarray(contour, dtype=float)

    if (
        contour.ndim != 2
        or contour.shape[1] != 2
        or len(contour) < 8
        or not np.isfinite(contour).all()
        or len(grid_hw) != 2
        or min(grid_hw) < 3
    ):
        raise ValueError(
            "A complete finite page contour and rectangular grid are required"
        )

    if cv2.contourArea(contour.astype(np.float32), oriented=True) < 0:
        contour = contour[::-1].copy()

    anchors = _four_anchors(contour)
    edge_points = []
    lengths = []

    for index in range(4):
        first, last = anchors[index], anchors[(index + 1) % 4]
        length = (last - first) % len(contour)

        if length < 2:
            raise ValueError("A detected page edge has insufficient contrast support")

        edge = contour[(first + np.arange(length + 1)) % len(contour)]
        lengths.append(float(np.linalg.norm(np.diff(edge, axis=0), axis=-1).sum()))
        count = grid_hw[1] if index % 2 == 0 else grid_hw[0]
        edge_points.append(_resample_line(edge, count))

    top, right, bottom_reverse, left_reverse = edge_points
    bottom, left = bottom_reverse[::-1], left_reverse[::-1]
    v, u = np.meshgrid(
        np.linspace(0, 1, grid_hw[0]), np.linspace(0, 1, grid_hw[1]), indexing="ij"
    )
    corners = (
        (1 - u)[..., None] * (1 - v)[..., None] * top[0]
        + u[..., None] * (1 - v)[..., None] * top[-1]
        + u[..., None] * v[..., None] * bottom[-1]
        + (1 - u)[..., None] * v[..., None] * bottom[0]
    )
    grid = (
        (1 - v)[..., None] * top[None]
        + v[..., None] * bottom[None]
        + (1 - u)[..., None] * left[:, None]
        + u[..., None] * right[:, None]
        - corners
    )
    grid[0], grid[-1] = top, bottom
    grid[:, 0], grid[:, -1] = left, right
    ratio = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3])
    return grid, float(ratio), contour[anchors]


def _refine_contrast(photo, contour):
    tangent = np.roll(contour, -3, axis=0) - np.roll(contour, 3, axis=0)
    normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    offsets = np.linspace(-5, 5, 41)
    centers = contour[:, None] + normal[:, None] * offsets[None, :, None]
    probes = []

    for sign in (-1, 1):
        points = centers + 0.75 * sign * normal[:, None]
        sampled = cv2.remap(
            photo,
            points[..., 0].astype(np.float32),
            points[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        probes.append(sampled)

    contrast = np.linalg.norm(probes[1] - probes[0], axis=-1)
    contrast *= np.exp(-0.5 * (offsets / 3.0) ** 2)[None]
    selected = contrast.argmax(axis=-1)
    shifts = offsets[selected]
    shifts[contrast.max(axis=-1) < 0.025] = 0
    refined = contour + shifts[:, None] * normal
    return np.clip(refined, 0, np.array(photo.shape[1::-1]) - 1)


def detect_contrast_page(photo):
    source = as_float_image(photo, copy=False)

    if source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < 64:
        raise ValueError(
            "Page contrast requires an RGB photograph at least 64 pixels wide"
        )

    scale = min(1.0, 768 / max(source.shape[:2]))
    working = cv2.resize(
        source,
        (
            max(32, round(source.shape[1] * scale)),
            max(32, round(source.shape[0] * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )
    height, width = working.shape[:2]
    gray = cv2.cvtColor(np.rint(working * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(working.astype(np.float32), cv2.COLOR_RGB2LAB)
    band = max(2, round(min(height, width) * 0.025))
    border = np.ones((height, width), dtype=bool)
    border[band:-band, band:-band] = False
    background = np.median(lab[border], axis=0)
    deviations = np.median(np.abs(lab[border] - background), axis=0)
    color_scale = np.maximum(deviations * 1.4826, [5.0, 4.0, 4.0])
    distance = np.linalg.norm((lab - background) / color_scale, axis=-1)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks = [bright, 255 - bright]
    masks.extend(
        (distance > threshold).astype(np.uint8) * 255 for threshold in (2.0, 3.5)
    )
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 35, 100)
    masks.append(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    candidates = []

    for mask in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        for contour in contours:
            contour = contour.reshape(-1, 2)
            area = cv2.contourArea(contour)

            if len(contour) < 12 or not 0.08 <= area / (height * width) <= 0.95:
                continue

            x, y, box_width, box_height = cv2.boundingRect(contour)

            if (
                x <= 1
                or y <= 1
                or x + box_width >= width - 1
                or y + box_height >= height - 1
            ):
                continue

            hull_area = cv2.contourArea(cv2.convexHull(contour))
            convexity = area / max(hull_area, 1)
            center = contour.mean(axis=0)
            center_distance = np.linalg.norm((center / [width, height]) - 0.5)
            score = area * np.sqrt(convexity) / (1 + center_distance)
            candidates.append((score, contour))

    if not candidates:
        raise ValueError("RGB contrast did not identify a complete page contour")

    _, contour = max(candidates, key=lambda item: item[0])
    native_scale = np.array(source.shape[1::-1]) / np.array([width, height])
    contour = (contour.astype(float) + 0.5) * native_scale - 0.5
    contour = _refine_contrast(source, contour)
    grid, ratio, corners = contour_lattice(contour)
    mask = np.zeros(source.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
    return (
        grid,
        ratio,
        mask.astype(bool),
        {
            "boundary_method": "RGB contrast thresholds and native contrast profiles",
            "candidate_contours": len(candidates),
            "contour_source_xy": contour.tolist(),
            "corner_source_xy": corners.tolist(),
        },
    )


def typography_warp(base_grid, coefficients):
    coefficients = np.asarray(coefficients, dtype=float)

    if coefficients.shape != (8,) or not np.isfinite(coefficients).all():
        raise ValueError("The typography warp requires eight finite coefficients")

    height, width = base_grid.shape[:2]
    v, u = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    displaced = np.stack((u, v), axis=-1)
    index = 0

    for frequency_u, frequency_v in ((1, 1), (2, 1), (1, 2), (2, 2)):
        field = np.sin(np.pi * frequency_u * u) * np.sin(np.pi * frequency_v * v)
        displaced += field[..., None] * coefficients[index : index + 2]
        index += 2

    displaced[[0, -1]] = np.stack((u, v), axis=-1)[[0, -1]]
    displaced[:, [0, -1]] = np.stack((u, v), axis=-1)[:, [0, -1]]

    if (displaced < 0).any() or (displaced > 1).any():
        raise ValueError("A candidate typography warp lost complete page support")

    coordinates = [displaced[..., 1] * (height - 1), displaced[..., 0] * (width - 1)]
    grid = np.stack(
        [
            map_coordinates(base_grid[..., axis], coordinates, order=1)
            for axis in (0, 1)
        ],
        axis=-1,
    )
    grid[[0, -1]] = base_grid[[0, -1]]
    grid[:, [0, -1]] = base_grid[:, [0, -1]]
    return grid


def rectification_candidate(photo, grid, ratio, *, long_edge=1400):
    if not np.isfinite(ratio) or not 0.1 <= ratio <= 10:
        raise ValueError("The inferred page aspect is outside the supported range")

    height, width = (
        (long_edge, max(64, round(long_edge * ratio)))
        if ratio <= 1
        else (max(64, round(long_edge / ratio)), long_edge)
    )
    v, u = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    coordinates = [v * (grid.shape[0] - 1), u * (grid.shape[1] - 1)]
    mapping = np.stack(
        [map_coordinates(grid[..., axis], coordinates, order=1) for axis in (0, 1)],
        axis=-1,
    )

    if (mapping < 0).any() or (mapping > np.array(photo.shape[1::-1]) - 1).any():
        raise ValueError("A typography candidate lost native source support")

    image = cv2.remap(
        photo,
        mapping[..., 0].astype(np.float32),
        mapping[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
    )
    return np.clip(image, 0, 1), mapping


def fit_fixed_typography(photo, grid, ratio, bank, *, optimize=True):
    orientations = []

    for turns in range(4):
        oriented = np.rot90(grid, turns).copy()
        proportion = ratio if turns % 2 == 0 else 1 / ratio
        image, mapping = rectification_candidate(photo, oriented, proportion)
        boxes = glyph_boxes(image, maximum=64)

        if not len(boxes):
            continue

        matched = glyph_distances(masks_at_boxes(image, boxes), bank)
        orientations.append(
            (
                float(matched["scores"].mean()),
                turns,
                oriented,
                proportion,
                mapping,
                boxes,
                matched,
            )
        )

    if not orientations:
        return (
            grid,
            ratio,
            {
                "status": "no_glyphs",
                "objective_evaluations": 0,
                "uses_trained_weights": False,
            },
            {},
        )

    initial_score, turns, base, base_ratio, reference_map, boxes, matched = min(
        orientations, key=lambda item: item[0]
    )
    best_parameters = np.zeros(9)
    best_score = initial_score
    best_grid = base
    best_ratio = base_ratio
    evaluations = 0
    rejected = 0

    if optimize:
        for aspect_step, warp_step in ((0.12, 0.025), (0.05, 0.012), (0.02, 0.005)):
            for axis in range(9):
                origin = best_parameters.copy()
                step = aspect_step if axis == 0 else warp_step

                for sign in (-1, 1):
                    parameters = origin.copy()
                    parameters[axis] += sign * step
                    evaluations += 1

                    try:
                        candidate_grid = typography_warp(base, parameters[1:])
                        candidate_ratio = base_ratio * np.exp(parameters[0])
                        image, mapping = rectification_candidate(
                            photo, candidate_grid, candidate_ratio
                        )
                        tracked, _ = track_glyph_boxes(reference_map, mapping, boxes)
                        scores = glyph_distances(masks_at_boxes(image, tracked), bank)
                        penalty = 0.001 * parameters[0] ** 2
                        penalty += 0.002 * np.square(parameters[1:]).sum()
                        cost = float(scores["scores"].mean()) + penalty

                    except ValueError:
                        rejected += 1
                        continue

                    if cost < best_score - 1e-6:
                        best_score = cost
                        best_parameters = parameters
                        best_grid = candidate_grid
                        best_ratio = candidate_ratio

    centers = boxes[:, :2] + boxes[:, 2:] / 2
    coordinates = [centers[:, 1], centers[:, 0]]
    source_centers = np.stack(
        [
            map_coordinates(reference_map[..., axis], coordinates, order=1)
            for axis in (0, 1)
        ],
        axis=-1,
    )
    diagnostics = {
        "status": "fitted" if optimize else "orientation_only",
        "uses_trained_weights": False,
        "glyph_count": len(boxes),
        "quarter_turns_ccw": turns,
        "initial_font_score": initial_score,
        "final_regularized_font_score": best_score,
        "objective_evaluations": evaluations,
        "rejected_objective_candidates": rejected,
        "parameters": best_parameters.tolist(),
        "source_centers_xy": source_centers.tolist(),
        "support": "the same RGB-detected physical glyphs throughout fitting",
        "page_boundary_changed_by_font_fit": False,
    }
    arrays = {
        "glyph_source_centers": source_centers,
        "glyph_initial_font_scores": matched["scores"],
        "typographic_parameters": best_parameters,
    }
    return best_grid, float(best_ratio), diagnostics, arrays
