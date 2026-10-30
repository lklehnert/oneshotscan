"""RGB-only cast-shadow candidates; no trained weights or supplied calibration."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class CastShadowEvidence:
    page_points: np.ndarray
    shadow_points: np.ndarray
    shadow_scores: np.ndarray
    candidate_pairs: np.ndarray
    selected_pairs: np.ndarray
    selected_scores: np.ndarray
    projected_light: np.ndarray | None
    profile_contrast: np.ndarray
    profile_supported: np.ndarray
    summary: dict


def _sample_gray(gray, positions):
    positions = np.asarray(positions, dtype=np.float32)
    return cv2.remap(
        gray,
        positions[..., 0],
        positions[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _resample_contour(contour, count):
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=-1) > 1e-6
    points = points[keep]

    if len(points) < 4:
        raise ValueError("Page contour has insufficient distinct vertices")

    if cv2.contourArea(points.astype(np.float32), oriented=True) < 0:
        points = points[::-1]

    closed = np.concatenate((points, points[:1]))
    length = np.linalg.norm(np.diff(closed, axis=0), axis=-1)
    distances = np.concatenate(([0.0], np.cumsum(length)))
    queries = np.linspace(0, distances[-1], count, endpoint=False)
    return np.column_stack(
        [np.interp(queries, distances, closed[:, axis]) for axis in range(2)]
    )


def _outward_normals(points):
    tangents = np.roll(points, -2, axis=0) - np.roll(points, 2, axis=0)
    lengths = np.linalg.norm(tangents, axis=-1, keepdims=True)

    if (lengths < 1e-6).any():
        raise ValueError("Page contour has an undefined local tangent")

    tangents /= lengths
    return np.column_stack((tangents[:, 1], -tangents[:, 0]))


def _page_contour(gray, max_work_edge):
    height, width = gray.shape
    scale = min(1.0, max_work_edge / max(height, width))
    work_hw = (max(32, round(height * scale)), max(32, round(width * scale)))
    work = cv2.resize(gray, work_hw[::-1], interpolation=cv2.INTER_AREA)
    encoded = np.rint(work * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(encoded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = sorted(set([int(otsu), 120, 160, 200, 220]))
    best = None
    best_score = -np.inf

    for threshold in thresholds:
        binary = np.where(encoded > threshold, 255, 0).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            fraction = area / (work_hw[0] * work_hw[1])

            if not 0.08 <= fraction <= 0.93:
                continue

            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area / max(hull_area, 1)

            if solidity < 0.65:
                continue

            sampled = _resample_contour(contour, 96)
            normals = _outward_normals(sampled)
            inward = _sample_gray(work, (sampled - 3 * normals)[:, None])[:, 0]
            outward = _sample_gray(work, (sampled + 3 * normals)[:, None])[:, 0]
            contrast = float(np.median(inward - outward))
            score = np.sqrt(fraction) * solidity * contrast

            if contrast > 0.04 and score > best_score:
                native = (contour[:, 0].astype(float) + 0.5) * (
                    np.array([width, height]) / np.array(work_hw[::-1])
                ) - 0.5
                best = native
                best_score = score

    return best


def _refine_page_edge(gray, points, normals):
    offsets = np.linspace(-3, 3, 25)
    profiles = _sample_gray(
        gray, points[:, None] + normals[:, None] * offsets[None, :, None]
    )
    derivative = profiles[:, 2:] - profiles[:, :-2]
    indices = np.argmin(derivative, axis=1)
    strongest_drop = -derivative[np.arange(len(points)), indices]
    shift = offsets[indices + 1]
    usable = (
        (strongest_drop > 0.02) & (indices > 0) & (indices < derivative.shape[1] - 1)
    )
    shift = np.where(usable, shift, 0)
    return points + normals * shift[:, None]


def _shadow_band_edges(gray, points, normals, extent):
    offsets = np.arange(1, extent + 0.25, 0.5)
    positions = points[:, None] + normals[:, None] * offsets[None, :, None]
    supported = (
        (positions[..., 0] >= 0)
        & (positions[..., 0] <= gray.shape[1] - 1)
        & (positions[..., 1] >= 0)
        & (positions[..., 1] <= gray.shape[0] - 1)
    ).all(axis=1)
    profiles = _sample_gray(gray, positions)
    profiles = cv2.GaussianBlur(profiles, (5, 1), 0.8)
    far = profiles[:, int(0.75 * len(offsets)) :]
    background = np.median(far, axis=1)
    background_mad = np.median(np.abs(far - background[:, None]), axis=1)
    darkness = background[:, None] - profiles
    search_end = max(2, int(0.6 * len(offsets)))
    peak_indices = np.argmax(darkness[:, :search_end], axis=1)
    amplitude = darkness[np.arange(len(points)), peak_indices]
    edge_points = []
    scores = []

    for index, peak in enumerate(peak_indices):
        if (
            not supported[index]
            or amplitude[index] < 0.035
            or background_mad[index] > 0.04
        ):
            continue

        recovery = np.flatnonzero(
            (np.arange(len(offsets)) > peak + 1)
            & (darkness[index] < 0.35 * amplitude[index])
        )
        recovery = [
            position
            for position in recovery
            if position + 2 < len(offsets)
            and np.all(
                darkness[index, position : position + 3] < 0.5 * amplitude[index]
            )
        ]

        if not recovery:
            continue

        end = recovery[0]
        half_candidates = np.flatnonzero(
            darkness[index, peak + 1 : end + 1] <= 0.5 * amplitude[index]
        )

        if not len(half_candidates):
            continue

        right = peak + 1 + half_candidates[0]
        left = right - 1
        denominator = darkness[index, left] - darkness[index, right]
        fraction = (darkness[index, left] - 0.5 * amplitude[index]) / max(
            denominator, 1e-8
        )
        distance = offsets[left] + np.clip(fraction, 0, 1) * (
            offsets[right] - offsets[left]
        )

        if not 2 <= distance <= 0.7 * extent:
            continue

        edge_points.append(points[index] + normals[index] * distance)
        scores.append(
            amplitude[index] / (amplitude[index] + background_mad[index] + 0.05)
        )

    return (
        np.asarray(edge_points, dtype=float).reshape(-1, 2),
        np.asarray(scores, dtype=float),
        amplitude,
        supported,
    )


def _nearby_pairs(page_points, normals, shadow_points, extent):
    if not len(shadow_points):
        return np.empty((0, 2), dtype=int)

    count = min(8, len(shadow_points))
    distances, neighbors = cKDTree(shadow_points).query(
        page_points, k=list(range(1, count + 1)), distance_upper_bound=extent
    )
    valid = (distances >= 2) & np.isfinite(distances)
    rows, columns = np.nonzero(valid)
    shadow_indices = neighbors[rows, columns]
    displacement = shadow_points[shadow_indices] - page_points[rows]
    outward = np.sum(displacement * normals[rows], axis=-1)
    keep = outward > 0.15 * np.linalg.norm(displacement, axis=-1)
    return np.column_stack((rows[keep], shadow_indices[keep]))


def ray_pair_residuals(page_points, shadow_points, pairs, projected_light):
    """Distance of each proposed shadow point from its page-to-light image ray."""
    source = page_points[pairs[:, 0]]
    target = shadow_points[pairs[:, 1]]
    direction = projected_light[:2] - projected_light[2] * source
    lengths = np.linalg.norm(direction, axis=-1)
    displacement = target - source
    cross = direction[:, 0] * displacement[:, 1] - direction[:, 1] * displacement[:, 0]
    return np.where(lengths > 1e-10, np.abs(cross) / np.maximum(lengths, 1e-10), np.inf)


def _unique_matching(pairs, values):
    used_page = set()
    used_shadow = set()
    selected = []

    for row in np.argsort(-values, kind="stable"):
        page_index, shadow_index = pairs[row]

        if values[row] <= 0 or page_index in used_page or shadow_index in used_shadow:
            continue

        used_page.add(page_index)
        used_shadow.add(shadow_index)
        selected.append(row)

    return np.asarray(selected, dtype=int)


def _fit_projected_light(page_points, shadow_points, pairs, scores, rng, tolerance):
    if len(pairs) < 4:
        return None, np.empty((0, 2), dtype=int), np.empty(0)

    source = np.column_stack((page_points[pairs[:, 0]], np.ones(len(pairs))))
    target = np.column_stack((shadow_points[pairs[:, 1]], np.ones(len(pairs))))
    lines = np.cross(source, target)
    lines /= np.maximum(np.linalg.norm(lines[:, :2], axis=1, keepdims=True), 1e-10)
    training = (pairs[:, 0] // 8) % 2 == 0
    training_rows = np.flatnonzero(training)

    if len(training_rows) < 4:
        return None, np.empty((0, 2), dtype=int), np.empty(0)

    best_light = None
    best_score = (-1, -np.inf)

    for _ in range(192):
        first, second = rng.choice(training_rows, 2, replace=False)

        if pairs[first, 0] == pairs[second, 0] or pairs[first, 1] == pairs[second, 1]:
            continue

        light = np.cross(lines[first], lines[second])
        scale = np.max(np.abs(light))

        if scale < 1e-10:
            continue

        light /= scale
        residual = ray_pair_residuals(page_points, shadow_points, pairs, light)
        values = scores[pairs[:, 1]] * np.exp(-0.5 * (residual / tolerance) ** 2)
        values[(residual > tolerance) | ~training] = 0
        strongest = np.zeros(len(page_points))
        np.maximum.at(strongest, pairs[:, 0], values)
        score = (int((strongest > 0).sum()), float(strongest.sum()))

        if score > best_score:
            best_score = score
            best_light = light

    if best_light is None or best_score[0] < 4:
        return None, np.empty((0, 2), dtype=int), np.empty(0)

    residual = ray_pair_residuals(page_points, shadow_points, pairs, best_light)
    values = scores[pairs[:, 1]] * np.exp(-0.5 * (residual / tolerance) ** 2)
    values[residual > tolerance] = 0
    chosen = _unique_matching(pairs, values)
    return best_light, pairs[chosen], values[chosen]


def cast_shadow_evidence(photo, *, contour_nodes=1024, max_work_edge=960, seed=1741):
    """Select source-pixel shadow evidence from RGB alone.

    Shadow-band detections are not paired with their originating normal-profile
    page point. Nearby pair hypotheses instead undergo a common-light test.
    Ray agreement is not verified shadow correspondence or scanner accuracy.
    """
    photo = as_float_image(photo)

    if min(photo.shape[:2]) < 32 or contour_nodes < 64 or max_work_edge < 128:
        raise ValueError(
            "Shadow evidence requires a complete RGB image and valid sampling"
        )

    gray = np.asarray(photo @ np.array([0.2126, 0.7152, 0.0722]), dtype=np.float32)
    contour = _page_contour(gray, max_work_edge)

    if contour is None:
        return CastShadowEvidence(
            np.empty((0, 2)),
            np.empty((0, 2)),
            np.empty(0),
            np.empty((0, 2), dtype=int),
            np.empty((0, 2), dtype=int),
            np.empty(0),
            None,
            np.empty(0),
            np.empty(0, dtype=bool),
            {"status": "page_not_found", "boundary_candidate_fraction": 0.0},
        )

    points = _resample_contour(contour, contour_nodes)
    normals = _outward_normals(points)
    points = _refine_page_edge(gray, points, normals)
    extent = min(96.0, max(16.0, 0.08 * min(gray.shape)))
    shadow_points, shadow_scores, contrast, supported = _shadow_band_edges(
        gray, points, normals, extent
    )
    pairs = _nearby_pairs(points, normals, shadow_points, extent)
    light, selected, selected_scores = _fit_projected_light(
        points, shadow_points, pairs, shadow_scores, np.random.default_rng(seed), 2.0
    )
    fit_nodes = (np.arange(len(points)) // 8) % 2 == 0
    chosen_nodes = np.zeros(len(points), dtype=bool)
    chosen_nodes[selected[:, 0]] = True
    summary = {
        "status": "candidates" if len(selected) else "no_shadow_associations",
        "page_nodes": len(points),
        "shadow_band_edge_points": len(shadow_points),
        "pair_hypotheses": len(pairs),
        "selected_unique_pairs": len(selected),
        "boundary_candidate_fraction": float(chosen_nodes.mean()),
        "fit_section_candidate_fraction": float(chosen_nodes[fit_nodes].mean()),
        "held_out_section_candidate_fraction": float(chosen_nodes[~fit_nodes].mean()),
        "unsupported_profile_fraction": float(1 - supported.mean()),
        "profile_search_extent_source_px": extent,
        "ray_fit_tolerance_source_px": 2.0,
        "correspondences_verified": False,
    }
    return CastShadowEvidence(
        points,
        shadow_points,
        shadow_scores,
        pairs,
        selected,
        selected_scores,
        light,
        contrast,
        supported,
        summary,
    )
