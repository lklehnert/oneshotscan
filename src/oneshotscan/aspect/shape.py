"""Boundary sampling and intrinsic surface-length labels shared by aspect models."""

import numpy as np


SIDE_SAMPLES = 8


def sample_side(points):
    points = np.asarray(points, dtype=float)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=-1))]

    if len(points) < 2 or distance[-1] <= 1e-9:
        raise ValueError("Aspect prediction needs four nondegenerate boundary sides")

    positions = np.linspace(0, distance[-1], SIDE_SAMPLES, endpoint=False)
    return np.stack(
        [np.interp(positions, distance, points[:, axis]) for axis in (0, 1)], axis=-1
    )


def boundary_samples(contour, corners):
    contour = np.asarray(contour, dtype=float)
    corners = np.asarray(corners, dtype=float)

    if contour.ndim != 2 or contour.shape[1] != 2 or corners.shape != (4, 2):
        raise ValueError(
            "Aspect prediction requires a contour and four ordered corners"
        )

    indices = np.linalg.norm(contour[:, None] - corners[None], axis=-1).argmin(axis=0)
    ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        contour = contour[::-1]
        indices = len(contour) - 1 - indices
        ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        raise ValueError("Boundary corner order is ambiguous")

    contour = np.roll(contour, -int(indices[0]), axis=0)
    contour = np.vstack((contour, contour[:1]))
    stops = [*ordered.tolist(), len(contour) - 1]
    sides = [
        contour[first : last + 1]
        for first, last in zip(stops[:-1], stops[1:], strict=True)
    ]
    return np.concatenate([sample_side(side) for side in sides])


def material_dimensions(xyz):
    width = np.median(np.linalg.norm(np.diff(xyz, axis=1), axis=-1).sum(axis=1))
    height = np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(axis=0))
    return width, height
