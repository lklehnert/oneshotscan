"""Recover a flat chart from intrinsic edge lengths by frame synchronization."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import MatrixRankWarning, eigsh, spsolve


@dataclass
class DistanceGraphEmbedding:
    coordinates: np.ndarray
    edges: np.ndarray
    diagnostics: dict


def lattice_triangles(grid_hw):
    if len(grid_hw) != 2 or any(type(size) is not int or size < 2 for size in grid_hw):
        raise ValueError("A lattice needs integer height and width of at least two")

    height, width = grid_hw
    rows, columns = np.meshgrid(
        np.arange(height - 1), np.arange(width - 1), indexing="ij"
    )
    first = (rows * width + columns).ravel()
    second = first + 1
    fourth = first + width
    third = fourth + 1
    return np.stack(
        (
            np.stack((first, second, third), axis=-1),
            np.stack((first, third, fourth), axis=-1),
        ),
        axis=1,
    ).reshape(-1, 3)


def distance_graph_edges(point_count, faces):
    faces = np.asarray(faces)

    if (
        type(point_count) is not int
        or point_count < 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or (faces < 0).any()
        or (faces >= point_count).any()
        or (np.diff(np.sort(faces, axis=1), axis=1) == 0).any()
        or len(np.unique(faces)) != point_count
        or len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces)
    ):
        raise ValueError("Distinct triangles covering every graph point are required")

    pairs = faces[:, ((0, 1), (0, 2), (1, 2))]
    edges, inverse, counts = np.unique(
        np.sort(pairs, axis=-1).reshape(-1, 2),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )

    if (counts > 2).any():
        raise ValueError("An edge may have at most two incident faces")

    # Adjacent positively oriented faces traverse their shared edge oppositely.
    directions = np.sign(pairs[:, :, 1] - pairs[:, :, 0])
    directions[:, 1] *= -1
    direction_sum = np.bincount(
        inverse, weights=directions.ravel(), minlength=len(edges)
    )

    if (direction_sum[counts == 2] != 0).any():
        raise ValueError("Adjacent faces must have consistent winding")

    return edges, inverse.reshape(-1, 3)


def local_triangle_frames(face_edge_indices, lengths):
    face_lengths = lengths[face_edge_indices]
    first = face_lengths[:, 0]
    second = face_lengths[:, 1]
    opposite = face_lengths[:, 2]
    horizontal = (np.square(first) + np.square(second) - np.square(opposite)) / (
        2 * first
    )
    vertical_squared = np.square(second) - np.square(horizontal)
    tolerance = np.square(face_lengths.max(axis=1)) * 1e-12

    if (vertical_squared <= tolerance).any():
        raise ValueError("Edge lengths violate a nondegenerate triangle metric")

    frames = np.zeros((len(face_lengths), 3, 2), dtype=np.float64)
    frames[:, 1, 0] = first
    frames[:, 2, 0] = horizontal
    frames[:, 2, 1] = np.sqrt(vertical_squared)
    return frames


def _edge_incidents(faces, face_edge_indices, edge_count):
    incidents = [[] for _ in range(edge_count)]
    local_pairs = ((0, 1), (0, 2), (1, 2))

    for face_index, face in enumerate(faces):
        for local_edge, (first, second) in enumerate(local_pairs):
            if face[first] > face[second]:
                first, second = second, first

            edge_index = face_edge_indices[face_index, local_edge]
            incidents[edge_index].append((face_index, first, second))

    return incidents


def _synchronize_frames(frames, incidents, weights):
    face_count = len(frames)
    links = []

    for edge_index, observations in enumerate(incidents):
        if len(observations) != 2:
            continue

        first_face, first_start, first_end = observations[0]
        second_face, second_start, second_end = observations[1]
        first_vector = frames[first_face, first_end] - frames[first_face, first_start]
        second_vector = (
            frames[second_face, second_end] - frames[second_face, second_start]
        )
        offset = np.arctan2(first_vector[1], first_vector[0]) - np.arctan2(
            second_vector[1], second_vector[0]
        )
        links.append((first_face, second_face, offset, weights[edge_index]))

    if face_count == 1:
        return np.ones(1, dtype=np.complex128), np.empty(0), 0.0

    if not links:
        raise ValueError("Triangle frames need a connected shared-edge graph")

    rows, columns, values = [], [], []

    for first, second, offset, weight in links:
        phase = np.exp(1j * offset)
        rows.extend((first, first, second, second))
        columns.extend((first, second, first, second))
        values.extend((weight, -weight * phase.conjugate(), -weight * phase, weight))

    laplacian = sparse.coo_matrix(
        (values, (rows, columns)), shape=(face_count, face_count), dtype=np.complex128
    ).tocsr()
    components, _ = connected_components(abs(laplacian), directed=False)

    if components != 1:
        raise ValueError("Triangle frames need a connected shared-edge graph")

    if face_count <= 4:
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian.toarray())
        eigenvalue, vector = eigenvalues[0], eigenvectors[:, 0]
    else:
        eigenvalues, eigenvectors = eigsh(
            laplacian,
            k=1,
            sigma=-1e-8,
            which="LM",
            v0=np.ones(face_count, dtype=np.complex128),
            tol=1e-11,
            maxiter=max(1000, face_count * 10),
        )
        eigenvalue, vector = eigenvalues[0], eigenvectors[:, 0]

    if (np.abs(vector) < 1e-12).any() or not np.isfinite(vector).all():
        raise ValueError("Angular synchronization did not determine every face frame")

    rotations = vector / np.abs(vector)
    rotations /= rotations[0]
    residuals = np.array(
        [
            abs(np.angle(rotations[second] / (np.exp(1j * offset) * rotations[first])))
            for first, second, offset, _ in links
        ]
    )
    return rotations, residuals, float(eigenvalue)


def _positions_from_frames(point_count, edges, frames, incidents, rotations, weights):
    vectors = np.empty(len(edges), dtype=np.complex128)

    for edge_index, observations in enumerate(incidents):
        estimates = []

        for face_index, first, second in observations:
            delta = frames[face_index, second] - frames[face_index, first]
            estimates.append(rotations[face_index] * complex(*delta))

        vectors[edge_index] = np.mean(estimates)

    row_indices = np.repeat(np.arange(len(edges)), 2)
    incidence = sparse.coo_matrix(
        (np.tile((-1.0, 1.0), len(edges)), (row_indices, edges.ravel())),
        shape=(len(edges), point_count),
    ).tocsr()
    reduced = incidence[:, 1:]
    weighted = reduced.multiply(weights[:, None])
    laplacian = (reduced.T @ weighted).tocsc()
    desired = np.stack((vectors.real, vectors.imag), axis=-1)
    right_hand = reduced.T @ (weights[:, None] * desired)

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)

        try:
            solution = spsolve(laplacian, right_hand)
        except (MatrixRankWarning, RuntimeError) as error:
            raise ValueError(
                "The graph does not determine a connected chart"
            ) from error

    coordinates = np.concatenate((np.zeros((1, 2)), solution), axis=0)

    if not np.isfinite(coordinates).all():
        raise ValueError("Distance graph realization produced nonfinite coordinates")

    return coordinates


def realize_distance_graph(point_count, faces, lengths, *, weights=None):
    """Decode lengths with arbitrary translation and rotation.

    Face vertex order supplies a consistently oriented image triangulation.
    Scale follows the distances. The primitive checks local orientation only;
    a complete scanner must also check overlap, boundary support and coverage.
    """
    faces = np.asarray(faces)
    edges, face_edge_indices = distance_graph_edges(point_count, faces)
    lengths = np.asarray(lengths, dtype=np.float64)
    weights = (
        np.ones(len(edges), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )

    if (
        lengths.shape != (len(edges),)
        or weights.shape != lengths.shape
        or not np.isfinite(lengths).all()
        or not np.isfinite(weights).all()
        or (lengths <= 0).any()
        or (weights <= 0).any()
    ):
        raise ValueError("Every edge needs a finite positive length and weight")

    frames = local_triangle_frames(face_edge_indices, lengths)
    incidents = _edge_incidents(faces, face_edge_indices, len(edges))
    rotations, angular_residuals, eigenvalue = _synchronize_frames(
        frames, incidents, weights
    )
    coordinates = _positions_from_frames(
        point_count, edges, frames, incidents, rotations, weights
    )
    first = coordinates[faces[:, 1]] - coordinates[faces[:, 0]]
    second = coordinates[faces[:, 2]] - coordinates[faces[:, 0]]
    area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]

    if (area <= lengths.min() ** 2 * 1e-10).any():
        raise ValueError("The realized chart reverses or collapses a triangle")

    fitted_lengths = np.linalg.norm(
        coordinates[edges[:, 1]] - coordinates[edges[:, 0]], axis=-1
    )
    relative = np.abs(fitted_lengths / lengths - 1)
    diagnostics = {
        "points": point_count,
        "edges": len(edges),
        "faces": len(faces),
        "local_orientation_valid": True,
        "global_overlap_checked": False,
        "relative_length_error": {
            "median": float(np.median(relative)),
            "p95": float(np.quantile(relative, 0.95)),
            "maximum": float(relative.max()),
        },
        "angular_residual_radians": {
            "median": (
                float(np.median(angular_residuals)) if angular_residuals.size else 0.0
            ),
            "p95": (
                float(np.quantile(angular_residuals, 0.95))
                if angular_residuals.size
                else 0.0
            ),
            "maximum": (
                float(angular_residuals.max()) if angular_residuals.size else 0.0
            ),
        },
        "connection_laplacian_eigenvalue": eigenvalue,
    }
    return DistanceGraphEmbedding(coordinates, edges, diagnostics)
