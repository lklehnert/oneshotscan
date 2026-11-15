"""A disclosed sparse geometry proxy for real photos lacking dense annotations.

Correspondences are detected ONCE between the untouched photo and flat reference,
never redetected/selected per rectification. They are noisy feature matches, not
ground truth. Scoring permits a global affine gauge on calibration matches only;
all held-out matches and unsupported points remain in the reported errors.
"""

import cv2
import numpy as np
from scipy.spatial import Delaunay

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid


def invert_grid(xy, points, *, alignment="endpoints", tolerance_px=0.05):
    """Invert a positive bilinear map at sparse source pixels, checking replay."""
    points = np.asarray(points, dtype=np.float64)
    rows, columns = xy.shape[:2]
    if alignment == "endpoints":
        domain = uv_lattice((rows, columns))
    else:
        u, v = np.meshgrid(
            (np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows
        )
        domain = np.stack([u, v], -1)
    triangulation = Delaunay(xy.reshape(-1, 2))
    simplex = triangulation.find_simplex(points)
    supported = simplex >= 0
    safe = np.maximum(simplex, 0)
    affine = triangulation.transform[safe]
    first = np.einsum("nij,nj->ni", affine[:, :2], points - affine[:, 2])
    weights = np.concatenate([first, 1 - first.sum(-1, keepdims=True)], -1)
    vertices = domain.reshape(-1, 2)[triangulation.simplices[safe]]
    uv = np.einsum("ni,nij->nj", weights, vertices)
    epsilon = 1e-5
    for _ in range(8):
        current = sample_grid(xy, uv, alignment=alignment)
        dx = (
            sample_grid(xy, uv + [epsilon, 0], alignment=alignment)
            - sample_grid(xy, uv - [epsilon, 0], alignment=alignment)
        ) / (2 * epsilon)
        dy = (
            sample_grid(xy, uv + [0, epsilon], alignment=alignment)
            - sample_grid(xy, uv - [0, epsilon], alignment=alignment)
        ) / (2 * epsilon)
        determinant = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
        stable = np.abs(determinant) > 1e-10
        supported &= stable
        difference = current - points
        step = np.zeros_like(uv)
        step[stable, 0] = (
            dy[stable, 1] * difference[stable, 0]
            - dy[stable, 0] * difference[stable, 1]
        ) / determinant[stable]
        step[stable, 1] = (
            -dx[stable, 1] * difference[stable, 0]
            + dx[stable, 0] * difference[stable, 1]
        ) / determinant[stable]
        step /= np.maximum(1, np.linalg.norm(step, axis=-1, keepdims=True) / 0.2)
        uv -= step
    replay = sample_grid(xy, uv, alignment=alignment)
    supported &= np.linalg.norm(replay - points, axis=-1) <= tolerance_px
    supported &= (uv >= 0).all(-1) & (uv <= 1).all(-1)
    return uv, supported


def resized_gray(photo, long_edge=1600):
    h, w = photo.shape[:2]
    scale = min(1, long_edge / max(h, w))
    gray = cv2.cvtColor(np.rint(photo * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(
        gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    return small, np.array([w / small.shape[1], h / small.shape[0]])


def common_correspondences(photo, reference):
    """Mutual ratio-test SIFT, no deformation-dependent geometric rejection."""
    source, source_scale = resized_gray(photo)
    target, target_scale = resized_gray(reference)
    sift = cv2.SIFT_create(nfeatures=6000)
    source_keys, a = sift.detectAndCompute(source, None)
    target_keys, b = sift.detectAndCompute(target, None)
    if a is None or b is None:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def qualified(first, second):
        return {
            m.queryIdx: m.trainIdx
            for pair in matcher.knnMatch(first, second, k=2)
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.65 * n.distance
        }

    forward, backward = qualified(a, b), qualified(b, a)
    pairs = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    # Match construction is identical for every model. No scan images enter SIFT.
    source_xy = np.array([source_keys[i].pt for i, j in pairs]).reshape(-1, 2)
    target_xy = np.array([target_keys[j].pt for i, j in pairs]).reshape(-1, 2)
    return (source_xy + 0.5) * source_scale - 0.5, (
        target_xy + 0.5
    ) * target_scale - 0.5


def affine_gauge_errors(uv, supported, reference_xy, reference_hw):
    """Fit on half of common matches, score every match in the other half."""
    count = len(uv)
    diagonal = float(np.hypot(*reference_hw))
    order = np.random.default_rng(20261115).permutation(count)
    calibration = order[::2]
    evaluation = order[1::2]
    error = np.full(len(evaluation), diagonal)
    valid_calibration = calibration[supported[calibration]]
    matrix = np.column_stack([uv, np.ones(count)])
    if len(valid_calibration) >= 6:
        a = matrix[valid_calibration]
        b = reference_xy[valid_calibration]
        weights = np.ones(len(a))
        coefficient = None
        for _ in range(8):
            root = np.sqrt(weights)[:, None]
            coefficient, _, rank, _ = np.linalg.lstsq(a * root, b * root, rcond=None)
            if rank < 3:
                break
            residual = np.linalg.norm(a @ coefficient - b, axis=-1)
            weights = np.minimum(1, 0.01 * diagonal / np.maximum(residual, 1e-8))
        if rank == 3:
            valid = supported[evaluation]
            error[valid] = np.linalg.norm(
                matrix[evaluation[valid]] @ coefficient
                - reference_xy[evaluation[valid]],
                axis=-1,
            )
    return error / diagonal, evaluation, calibration
