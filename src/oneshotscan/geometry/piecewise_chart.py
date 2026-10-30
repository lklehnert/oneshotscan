"""Explicit piecewise-affine sampling with overlap and support diagnostics."""

import numpy as np
from scipy.spatial import cKDTree


def sample_triangle_field(
    vertices,
    faces,
    values,
    queries,
    *,
    barycentric_tolerance=1e-8,
    value_tolerance=1e-6,
):
    """Interpolate on supplied faces and flag inconsistent overlapping values.

    Unsupported/ambiguous queries remain invalid. No extrapolation, boundary
    clamping or replacement triangulation is used.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    values = np.asarray(values, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)

    if (
        vertices.ndim != 2
        or vertices.shape[1] != 2
        or len(vertices) < 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or not len(faces)
        or (faces < 0).any()
        or (faces >= len(vertices)).any()
        or values.ndim != 2
        or values.shape[0] != len(vertices)
        or values.shape[1] < 1
        or queries.ndim != 2
        or queries.shape[1] != 2
        or not len(queries)
        or not np.isfinite(vertices).all()
        or not np.isfinite(values).all()
        or not np.isfinite(queries).all()
        or not np.isfinite(barycentric_tolerance)
        or not 0 <= barycentric_tolerance <= 1e-3
        or not np.isfinite(value_tolerance)
        or value_tolerance < 0
    ):
        raise ValueError("Triangle interpolation requires finite compatible fields")

    tree = cKDTree(queries)
    result = np.full((len(queries), values.shape[1]), np.nan)
    hits = np.zeros(len(queries), dtype=np.int32)
    ambiguous = np.zeros(len(queries), dtype=bool)
    collapsed = 0

    for face in faces:
        triangle = vertices[face]
        center = triangle.mean(axis=0)
        radius = float(np.linalg.norm(triangle - center, axis=-1).max())
        first = triangle[1] - triangle[0]
        second = triangle[2] - triangle[0]
        determinant = first[0] * second[1] - first[1] * second[0]

        if abs(determinant) <= max(radius * radius * 1e-14, 1e-30):
            collapsed += 1
            continue

        indices = np.asarray(
            tree.query_ball_point(center, radius * (1 + 4 * barycentric_tolerance)),
            dtype=np.int64,
        )

        if not len(indices):
            continue

        relative = queries[indices] - triangle[0]
        first_weight = (
            relative[:, 0] * second[1] - relative[:, 1] * second[0]
        ) / determinant
        second_weight = (
            first[0] * relative[:, 1] - first[1] * relative[:, 0]
        ) / determinant
        weights = np.stack(
            (1 - first_weight - second_weight, first_weight, second_weight), axis=-1
        )
        inside = (weights >= -barycentric_tolerance).all(axis=-1)
        indices = indices[inside]
        interpolated = weights[inside] @ values[face]
        existing = hits[indices] > 0

        if existing.any():
            difference = np.linalg.norm(
                result[indices[existing]] - interpolated[existing], axis=-1
            )
            ambiguous[indices[existing]] |= difference > value_tolerance

        first_hits = ~existing
        result[indices[first_hits]] = interpolated[first_hits]
        hits[indices] += 1

    valid = (hits > 0) & ~ambiguous
    result[~valid] = np.nan
    diagnostics = {
        "queries": len(queries),
        "unsupported_queries": int((hits == 0).sum()),
        "ambiguous_queries": int(ambiguous.sum()),
        "collapsed_faces": collapsed,
        "valid_fraction": float(valid.mean()),
    }
    return result, valid, diagnostics
