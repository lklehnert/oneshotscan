"""Unsupervised within-photo motif registration for classical geometry cues."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class PrintedMotif:
    source_xy: np.ndarray
    patch_to_source: np.ndarray
    patch: np.ndarray
    descriptor: np.ndarray
    holes: int


@dataclass
class MotifMatch:
    first: int
    second: int
    forward: np.ndarray
    reverse: np.ndarray
    correlation: float
    inverse_cycle_rms: float
    triangle_cycles: int = 0
    triangle_cycle_rms: float | None = None


def _rgb_u8(photo):
    photo = np.asarray(photo)

    if photo.ndim != 3 or photo.shape[2] != 3 or min(photo.shape[:2]) < 32:
        raise ValueError("Motif detection needs an RGB photograph of at least 32px")

    if photo.dtype == np.uint8:
        return photo

    if (
        not np.issubdtype(photo.dtype, np.floating)
        or not np.isfinite(photo).all()
        or photo.min() < 0
        or photo.max() > 1
    ):
        raise ValueError("Motif RGB must be uint8 or finite floats in [0, 1]")

    return np.rint(photo * 255).astype(np.uint8)


def detect_printed_motifs(photo, *, maximum_edge=2048, maximum_motifs=1500):
    photo = _rgb_u8(photo)

    if (
        type(maximum_edge) is not int
        or maximum_edge < 64
        or type(maximum_motifs) is not int
        or maximum_motifs < 1
    ):
        raise ValueError("Motif analysis limits must be positive integers")

    ratio = min(1.0, maximum_edge / max(photo.shape[:2]))
    height, width = (max(32, round(size * ratio)) for size in photo.shape[:2])
    small = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    count, labels, statistics, centers = cv2.connectedComponentsWithStats(ink)
    source_scale = np.array(photo.shape[1::-1], dtype=float) / (width, height)
    candidates = []

    for index in range(1, count):
        x, y, box_width, box_height, area = statistics[index]
        fill = area / (box_width * box_height)

        if (
            not 6 <= area <= 1200
            or not 3 <= box_height <= 100
            or not 2 <= box_width <= 100
            or not 0.08 <= fill <= 0.85
            or not 0.12 <= box_width / box_height <= 8
            or x < 1
            or y < 1
            or x + box_width >= width - 1
            or y + box_height >= height - 1
        ):
            continue

        mask = (labels[y : y + box_height, x : x + box_width] == index).astype(np.uint8)
        moments = cv2.moments(mask)
        covariance = (
            np.array(
                [[moments["mu20"], moments["mu11"]], [moments["mu11"], moments["mu02"]]]
            )
            / moments["m00"]
        )
        eigenvalues = np.linalg.eigvalsh(covariance)

        if eigenvalues[0] <= 0 or eigenvalues[0] / eigenvalues[1] < 0.02:
            continue

        _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = int((hierarchy[0, :, 3] >= 0).sum()) if hierarchy is not None else 0
        resized = cv2.resize(
            mask.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA
        )
        patch = cv2.copyMakeBorder(resized, 8, 8, 8, 8, cv2.BORDER_CONSTANT)
        patch = cv2.GaussianBlur(patch, (0, 0), 0.7)
        descriptor = cv2.resize(patch, (16, 16), interpolation=cv2.INTER_AREA).ravel()
        descriptor /= max(float(np.linalg.norm(descriptor)), 1e-8)
        transform = np.eye(3)
        transform[0, 0] = box_width / 32 * source_scale[0]
        transform[1, 1] = box_height / 32 * source_scale[1]
        transform[0, 2] = (x - 8 * box_width / 32 + box_width / 64) * source_scale[
            0
        ] - 0.5
        transform[1, 2] = (y - 8 * box_height / 32 + box_height / 64) * source_scale[
            1
        ] - 0.5
        center = (centers[index] + 0.5) * source_scale - 0.5
        candidates.append(
            (area, PrintedMotif(center, transform, patch, descriptor.copy(), holes))
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in candidates[:maximum_motifs]]


def affine_cycle_rms(transform, *, patch_size=48):
    axis = np.array([8.0, patch_size / 2, patch_size - 8.0])
    x, y = np.meshgrid(axis, axis)
    points = np.stack((x.ravel(), y.ravel(), np.ones(9)), axis=-1)
    residual = points @ transform.T - points
    return float(np.sqrt(np.mean(np.sum(np.square(residual[:, :2]), axis=-1))))


def register_motif_pair(first, second, *, maximum_iterations=80):
    if type(maximum_iterations) is not int or maximum_iterations < 1:
        raise ValueError("Registration iterations must be a positive integer")

    criteria = (
        cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
        maximum_iterations,
        1e-6,
    )
    forward = np.eye(3, dtype=np.float64)
    reverse = np.eye(3, dtype=np.float64)

    try:
        first_score, first_warp = cv2.findTransformECC(
            first.patch,
            second.patch,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_AFFINE,
            criteria,
            None,
            3,
        )
        second_score, second_warp = cv2.findTransformECC(
            second.patch,
            first.patch,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_AFFINE,
            criteria,
            None,
            3,
        )
    except cv2.error as error:
        raise ValueError("Repeated-motif registration did not converge") from error

    forward[:2] = first_warp
    reverse[:2] = second_warp

    for transform in (forward, reverse):
        linear = transform[:2, :2]

        if (
            not np.isfinite(transform).all()
            or not 0.3 <= np.linalg.det(linear) <= 3
            or np.linalg.cond(linear) > 8
        ):
            raise ValueError("Motif registration has unsupported affine distortion")

    rms = max(affine_cycle_rms(reverse @ forward), affine_cycle_rms(forward @ reverse))
    return forward, reverse, float(min(first_score, second_score)), rms


def match_repeated_motifs(motifs, *, neighbors=6, minimum_correlation=0.97):
    if type(neighbors) is not int or neighbors < 1 or not 0 < minimum_correlation < 1:
        raise ValueError("Motif matching settings are invalid")

    if len(motifs) < 3:
        return [], {"candidate_pairs": 0, "registered_pairs": 0, "cyclic_pairs": 0}

    descriptors = np.stack([motif.descriptor for motif in motifs])
    _, nearest = cKDTree(descriptors).query(
        descriptors, k=min(neighbors + 1, len(motifs))
    )
    candidates = set()

    for first, indices in enumerate(nearest):
        for second in indices:
            second = int(second)

            if first == second or motifs[first].holes != motifs[second].holes:
                continue

            separation = np.linalg.norm(
                motifs[first].source_xy - motifs[second].source_xy
            )

            if separation < 20:
                continue

            candidates.add(tuple(sorted((first, second))))

    matches = []

    for first, second in sorted(candidates):
        try:
            forward, reverse, score, inverse_rms = register_motif_pair(
                motifs[first], motifs[second]
            )
        except ValueError:
            continue

        if score >= minimum_correlation and inverse_rms <= 0.5:
            matches.append(
                MotifMatch(first, second, forward, reverse, score, inverse_rms)
            )

    adjacency = [set() for _ in motifs]
    directed = {}
    indexed = {}

    for index, match in enumerate(matches):
        adjacency[match.first].add(match.second)
        adjacency[match.second].add(match.first)
        directed[match.first, match.second] = match.forward
        directed[match.second, match.first] = match.reverse
        indexed[match.first, match.second] = index

    residuals = [[] for _ in matches]

    for first, links in enumerate(adjacency):
        for second in links:
            if second <= first:
                continue

            for third in links & adjacency[second]:
                if third <= second:
                    continue

                cycle = (
                    directed[third, first]
                    @ directed[second, third]
                    @ directed[first, second]
                )
                rms = affine_cycle_rms(cycle)

                for edge in ((first, second), (first, third), (second, third)):
                    residuals[indexed[edge]].append(rms)

    for match, cycles in zip(matches, residuals):
        match.triangle_cycles = len(cycles)
        match.triangle_cycle_rms = float(np.median(cycles)) if cycles else None

    return matches, {
        "candidate_pairs": len(candidates),
        "registered_pairs": len(matches),
        "cyclic_pairs": sum(
            match.triangle_cycles > 0 and match.triangle_cycle_rms <= 0.5
            for match in matches
        ),
        "uses_learned_weights": False,
        "uses_ocr": False,
        "uses_reference_document": False,
    }


def source_affine(first, second, match):
    """Map first-source glyph coordinates into second-source glyph coordinates."""
    return second.patch_to_source @ match.forward @ np.linalg.inv(first.patch_to_source)
