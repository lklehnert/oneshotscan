"""Classical least-squares conformal flattening of an explicit 3D mesh."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr


def structured_triangles(shape):
    if len(shape) != 2 or min(shape) < 2:
        raise ValueError("Surface triangles require at least a two by two grid")

    nodes = np.arange(np.prod(shape)).reshape(shape)
    top_left = nodes[:-1, :-1].ravel()
    top_right = nodes[:-1, 1:].ravel()
    bottom_left = nodes[1:, :-1].ravel()
    bottom_right = nodes[1:, 1:].ravel()
    return np.concatenate(
        (
            np.column_stack((top_left, top_right, bottom_right)),
            np.column_stack((top_left, bottom_right, bottom_left)),
        )
    )


def flatten_surface(vertices, triangles, anchors):
    """Solve discrete Cauchy-Riemann equations with two positional anchors.

    The returned chart has arbitrary scale and rotation. Its free boundary does
    not assume a page rectangle or externally supplied paper dimensions.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    anchors = np.asarray(anchors)

    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 4
        or not np.isfinite(vertices).all()
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or not np.issubdtype(triangles.dtype, np.integer)
        or (triangles < 0).any()
        or (triangles >= len(vertices)).any()
        or anchors.shape != (2,)
        or not np.issubdtype(anchors.dtype, np.integer)
        or (anchors < 0).any()
        or (anchors >= len(vertices)).any()
        or anchors[0] == anchors[1]
    ):
        raise ValueError(
            "Flattening requires finite vertices, valid faces and two anchors"
        )

    triangle_points = vertices[triangles]
    first = triangle_points[:, 1] - triangle_points[:, 0]
    second = triangle_points[:, 2] - triangle_points[:, 0]
    length = np.linalg.norm(first, axis=-1)
    cross_length = np.linalg.norm(np.cross(first, second), axis=-1)

    if (length < 1e-12).any() or (cross_length < 1e-12).any():
        raise ValueError("Degenerate triangles cannot define conformal coordinates")

    local_x = np.sum(first * second, axis=-1) / length
    local_y = cross_length / length
    gradient_x = np.column_stack((-local_y, local_y, np.zeros(len(length))))
    gradient_y = np.column_stack((local_x - length, -local_x, length))
    factor = np.sqrt(cross_length / 2) / cross_length
    gradient_x *= factor[:, None]
    gradient_y *= factor[:, None]
    face_indices = np.arange(len(triangles))
    count = len(vertices)
    rows = np.concatenate(
        (np.repeat(face_indices, 6), np.repeat(face_indices + len(triangles), 6))
    )
    columns = np.tile(np.column_stack((triangles, triangles + count)).ravel(), 2)
    coefficients = np.concatenate(
        (
            np.column_stack((gradient_x, -gradient_y)).ravel(),
            np.column_stack((gradient_y, gradient_x)).ravel(),
        )
    )
    equations = sparse.coo_matrix(
        (coefficients, (rows, columns)), shape=(2 * len(triangles), 2 * count)
    ).tocsr()
    mesh_edges = np.concatenate(
        (triangles[:, :2], triangles[:, 1:], triangles[:, [2, 0]])
    )
    adjacency = sparse.coo_matrix(
        (np.ones(len(mesh_edges)), mesh_edges.T), shape=(count, count)
    )

    if connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError("Flattening requires one connected surface")

    fixed = np.array([anchors[0], anchors[1], anchors[0] + count, anchors[1] + count])
    anchor_distance = np.linalg.norm(vertices[anchors[1]] - vertices[anchors[0]])

    if anchor_distance < 1e-12:
        raise ValueError("Anchors must have nonzero spatial separation")

    fixed_values = np.array([0, anchor_distance, 0, 0])
    free = np.setdiff1d(np.arange(2 * count), fixed)
    solution = lsmr(
        equations[:, free],
        -equations[:, fixed] @ fixed_values,
        atol=1e-12,
        btol=1e-12,
        maxiter=max(2000, 3 * count),
    )

    if solution[1] not in (1, 2, 4, 5):
        raise ValueError(f"Conformal flattening did not converge: code {solution[1]}")

    coordinates = np.zeros(2 * count)
    coordinates[fixed] = fixed_values
    coordinates[free] = solution[0]
    chart = np.column_stack((coordinates[:count], coordinates[count:]))
    area_vectors = chart[triangles[:, 1:]] - chart[triangles[:, :1]]
    signed_area = (
        area_vectors[:, 0, 0] * area_vectors[:, 1, 1]
        - area_vectors[:, 0, 1] * area_vectors[:, 1, 0]
    )
    diagnostics = {
        "iterations": int(solution[2]),
        "conformal_residual_norm": float(np.linalg.norm(equations @ coordinates)),
        "nonpositive_face_fraction": float((signed_area <= 0).mean()),
        "global_overlap_checked": False,
        "boundary_conditions": "two anchors; otherwise free boundary",
    }
    return chart, diagnostics


def rectangle_gauge(chart, corner_indices):
    """Infer rectangle dimensions from four chart corners and align by similarity.

    Residual boundary curvature remains in the chart. No edge snapping, cropping
    or outside padding is performed.
    """
    chart = np.asarray(chart, dtype=np.float64)
    corner_indices = np.asarray(corner_indices)

    if (
        chart.ndim != 2
        or chart.shape[1] != 2
        or not np.isfinite(chart).all()
        or corner_indices.shape != (4,)
        or not np.issubdtype(corner_indices.dtype, np.integer)
        or (corner_indices < 0).any()
        or (corner_indices >= len(chart)).any()
        or len(np.unique(corner_indices)) != 4
    ):
        raise ValueError("Rectangle gauge requires four distinct ordered chart corners")

    corners = chart[corner_indices]
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=-1)
    width, height = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2

    if min(width, height) < 1e-12:
        raise ValueError("Collapsed corners cannot determine paper proportions")

    target = np.array([[0, 0], [width, 0], [width, height], [0, height]])
    origin = corners.mean(axis=0)
    centered = corners - origin
    reference = target - target.mean(axis=0)
    left, singular, right = np.linalg.svd(centered.T @ reference)
    rotation = left @ right
    scale = singular.sum() / np.sum(centered**2)
    aligned = (chart - origin) @ rotation * scale + target.mean(axis=0)
    normalized = aligned / [width, height]
    corner_residual = np.linalg.norm(aligned[corner_indices] - target, axis=-1)
    return normalized, {
        "aspect_width_over_height": float(width / height),
        "corner_residual_relative_diagonal": (
            corner_residual / np.hypot(width, height)
        ).tolist(),
        "alignment": "similarity; reflection permitted to preserve supplied corner ordering",
    }
