"""Track a fixed set of physical glyph centers through candidate sampling maps."""

import numpy as np


def map_values_and_jacobians(mapping, points):
    mapping = np.asarray(mapping, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)

    if (
        mapping.ndim != 3
        or mapping.shape[-1] != 2
        or min(mapping.shape[:2]) < 2
        or points.ndim != 2
        or points.shape[-1] != 2
        or not np.isfinite(mapping).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError("Glyph tracking requires finite maps and N x 2 points")

    height, width = mapping.shape[:2]

    if (points < 0).any() or (points > [width - 1, height - 1]).any():
        raise ValueError("A physical glyph center lost output-frame support")

    x = np.minimum(np.floor(points[:, 0]).astype(int), width - 2)
    y = np.minimum(np.floor(points[:, 1]).astype(int), height - 2)
    dx = points[:, 0] - x
    dy = points[:, 1] - y
    p00 = mapping[y, x]
    p01 = mapping[y, x + 1]
    p10 = mapping[y + 1, x]
    p11 = mapping[y + 1, x + 1]
    upper = p00 * (1 - dx[:, None]) + p01 * dx[:, None]
    lower = p10 * (1 - dx[:, None]) + p11 * dx[:, None]
    values = upper * (1 - dy[:, None]) + lower * dy[:, None]
    derivative_x = (p01 - p00) * (1 - dy[:, None]) + (p11 - p10) * dy[:, None]
    derivative_y = lower - upper
    return values, np.stack((derivative_x, derivative_y), axis=-1)


def track_glyph_boxes(reference_map, candidate_map, boxes):
    boxes = np.asarray(boxes, dtype=float)

    if boxes.ndim != 2 or boxes.shape[1] != 4 or not len(boxes):
        raise ValueError("Glyph tracking requires nonempty N x 4 boxes")

    reference_centers = boxes[:, :2] + boxes[:, 2:] / 2
    source_centers, _ = map_values_and_jacobians(reference_map, reference_centers)
    scale = (np.array(candidate_map.shape[1::-1]) - 1) / (
        np.array(reference_map.shape[1::-1]) - 1
    )
    candidate_centers = reference_centers * scale

    for _ in range(20):
        values, jacobians = map_values_and_jacobians(candidate_map, candidate_centers)
        residual = values - source_centers

        if np.linalg.norm(residual, axis=-1).max() < 1e-4:
            break

        if (np.abs(np.linalg.det(jacobians)) < 1e-10).any():
            raise ValueError("A candidate glyph map has a singular local Jacobian")

        update = np.linalg.solve(jacobians, residual[..., None])[..., 0]
        lengths = np.linalg.norm(update, axis=-1)
        update *= np.minimum(1, 16 / np.maximum(lengths, 1e-12))[:, None]
        candidate_centers -= update

    values, _ = map_values_and_jacobians(candidate_map, candidate_centers)
    maximum_residual = float(np.linalg.norm(values - source_centers, axis=-1).max())

    if maximum_residual > 1e-3:
        raise ValueError("Glyph tracking did not preserve physical source centers")

    sizes = np.maximum(1, np.rint(boxes[:, 2:] * scale)).astype(int)
    origins = np.rint(candidate_centers - sizes / 2).astype(int)
    tracked = np.column_stack((origins, sizes))

    if (origins < 0).any() or (
        origins + sizes > np.array(candidate_map.shape[1::-1])
    ).any():
        raise ValueError("A tracked glyph box lost complete output support")

    return tracked, maximum_residual
