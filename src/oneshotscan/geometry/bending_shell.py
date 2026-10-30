"""Reconstruct a triangulated sheet from intrinsic shapes and signed bends."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import lstsq
from scipy.sparse.linalg import factorized, spsolve


@dataclass(frozen=True)
class BendingCode:
    shape_parameters: np.ndarray
    dihedral_radians: np.ndarray
    canonical_xyz: np.ndarray
    length_scale: float


class BendingTopology:
    """A fixed material triangulation with dual-face and vertex graph solves."""

    def __init__(self, grid_hw):
        if len(grid_hw) != 2 or any(
            type(size) is not int or size < 2 for size in grid_hw
        ):
            raise ValueError("A bending topology requires two integer grid sizes >= 2")

        self.grid_hw = tuple(grid_hw)
        height, width = grid_hw
        faces = []

        for row in range(height - 1):
            for column in range(width - 1):
                first = row * width + column
                faces.extend(
                    (
                        (first, first + 1, first + width),
                        (first + 1, first + width + 1, first + width),
                    )
                )

        self.faces = np.asarray(faces, dtype=np.int64)
        self.vertex_count = height * width
        self.face_count = len(self.faces)
        incidence = {}
        face_pairs = []
        local_pairs = []

        for face_index, face in enumerate(self.faces):
            for first, last in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted((int(face[first]), int(face[last]))))
                local = (first, last) if face[first] < face[last] else (last, first)

                if edge in incidence:
                    other_face, other_local = incidence.pop(edge)
                    face_pairs.append((other_face, face_index))
                    local_pairs.append((other_local, local))
                else:
                    incidence[edge] = (face_index, local)

        self.face_pairs = np.asarray(face_pairs, dtype=np.int64)
        self.local_pairs = np.asarray(local_pairs, dtype=np.int64)
        self.edge_count = len(self.face_pairs)
        vertex_edges = self.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        rows = np.repeat(np.arange(len(vertex_edges)), 2)
        values = np.tile([-1.0, 1.0], len(vertex_edges))
        self.vertex_incidence = sparse.coo_matrix(
            (values, (rows, vertex_edges.ravel())),
            shape=(len(vertex_edges), self.vertex_count),
        ).tocsr()
        self.reduced_incidence = self.vertex_incidence[:, 1:]
        laplacian = self.reduced_incidence.T @ self.reduced_incidence
        self.vertex_solver = factorized(laplacian.tocsc())

    def encode(self, vertices):
        vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)

        if vertices.shape != (self.vertex_count, 3) or not np.isfinite(vertices).all():
            raise ValueError("Bending supervision requires a finite complete XYZ mesh")

        triangles = vertices[self.faces]
        horizontal = triangles[:, 1] - triangles[:, 0]
        diagonal = triangles[:, 2] - triangles[:, 0]
        lengths = np.linalg.norm(horizontal, axis=-1)

        if (lengths <= 1e-12).any():
            raise ValueError("A mesh face has a zero-length reference edge")

        tangent = horizontal / lengths[:, None]
        along = np.sum(diagonal * tangent, axis=-1)
        perpendicular = diagonal - along[:, None] * tangent
        heights = np.linalg.norm(perpendicular, axis=-1)

        if (heights <= 1e-12).any():
            raise ValueError("A mesh face is degenerate")

        second = perpendicular / heights[:, None]
        normals = np.cross(tangent, second)
        frames = np.stack((tangent, second, normals), axis=-1)
        scale = float(np.sqrt(np.mean(lengths**2)) * max(self.grid_hw))
        intrinsic = np.column_stack(
            (np.log(lengths / scale), along / lengths, np.log(heights / lengths))
        )
        first, last = self.face_pairs.T
        edge_indices = self.faces[first[:, None], self.local_pairs[:, 0]]
        edges = vertices[edge_indices[:, 1]] - vertices[edge_indices[:, 0]]
        edges /= np.linalg.norm(edges, axis=-1, keepdims=True)
        sine = np.sum(edges * np.cross(normals[first], normals[last]), axis=-1)
        cosine = np.sum(normals[first] * normals[last], axis=-1)
        angles = np.arctan2(sine, cosine)
        canonical = (vertices - vertices[0]) @ frames[0] / scale
        return BendingCode(intrinsic, angles, canonical, scale)

    def local_coordinates(self, parameters):
        parameters = np.asarray(parameters, dtype=float)

        if (
            parameters.shape != (self.face_count, 3)
            or not np.isfinite(parameters).all()
        ):
            raise ValueError("Each triangle requires three finite intrinsic parameters")

        if (np.abs(parameters[:, (0, 2)]) > 30).any():
            raise ValueError("Intrinsic triangle parameters exceed numerical limits")

        length = np.exp(parameters[:, 0])
        local = np.zeros((self.face_count, 3, 3), dtype=float)
        local[:, 1, 0] = length
        local[:, 2, 0] = length * parameters[:, 1]
        local[:, 2, 1] = length * np.exp(parameters[:, 2])
        return local

    def relative_frames(self, local, angles):
        angles = np.asarray(angles, dtype=float)

        if angles.shape != (self.edge_count,) or not np.isfinite(angles).all():
            raise ValueError("Every interior mesh edge requires a finite signed bend")

        edge_frames = []

        for side in (0, 1):
            faces = self.face_pairs[:, side]
            pair = self.local_pairs[:, side]
            first = local[faces, pair[:, 0]]
            last = local[faces, pair[:, 1]]
            tangent = last - first
            tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
            normal = np.broadcast_to([0.0, 0.0, 1.0], tangent.shape)
            transverse = np.cross(normal, tangent)
            edge_frames.append(np.stack((tangent, transverse, normal), axis=-1))

        rotation = np.zeros((self.edge_count, 3, 3))
        rotation[:, 0, 0] = 1
        rotation[:, 1, 1] = np.cos(angles)
        rotation[:, 2, 2] = np.cos(angles)
        rotation[:, 1, 2] = -np.sin(angles)
        rotation[:, 2, 1] = np.sin(angles)
        return edge_frames[0] @ rotation @ edge_frames[1].transpose(0, 2, 1)

    def synchronize(self, relative):
        """Solve an anchored connection system, then project each frame to SO(3)."""
        first, last = self.face_pairs.T
        row_axis, column_axis = np.indices((3, 3))
        row = (3 * first[:, None, None] + row_axis).ravel()
        column = (3 * last[:, None, None] + column_axis).ravel()
        degree = np.bincount(self.face_pairs.ravel(), minlength=self.face_count)
        diagonal = np.arange(3 * self.face_count)
        matrix = sparse.coo_matrix(
            (
                np.r_[np.repeat(degree, 3), -relative.ravel(), -relative.ravel()],
                (np.r_[diagonal, row, column], np.r_[diagonal, column, row]),
            ),
            shape=(3 * self.face_count, 3 * self.face_count),
        ).tocsc()
        right_hand_side = -matrix[3:, :3].toarray()
        transposed = np.concatenate(
            (np.eye(3), spsolve(matrix[3:, 3:], right_hand_side)), axis=0
        ).reshape(self.face_count, 3, 3)
        raw = transposed.transpose(0, 2, 1)
        left, _, right = np.linalg.svd(raw)
        determinant = np.linalg.det(left @ right)
        left[:, :, -1] *= np.where(determinant < 0, -1, 1)[:, None]
        frames = left @ right
        frames[0] = np.eye(3)
        return frames

    def reconstruct(self, parameters, angles):
        local = self.local_coordinates(parameters)
        relative = self.relative_frames(local, angles)
        frames = self.synchronize(relative)
        local_edges = local[:, [1, 2, 0]] - local[:, [0, 1, 2]]
        displacements = np.einsum("fij,fkj->fki", frames, local_edges).reshape(-1, 3)
        right_hand_side = self.reduced_incidence.T @ displacements
        vertices = np.vstack((np.zeros((1, 3)), self.vertex_solver(right_hand_side)))
        residual = self.vertex_incidence @ vertices - displacements
        first, last = self.face_pairs.T
        connection_residual = frames[last] - frames[first] @ relative
        return vertices, {
            "maximum_edge_closure_residual": float(
                np.linalg.norm(residual, axis=-1).max()
            ),
            "maximum_frame_connection_residual": float(
                np.linalg.norm(connection_residual, axis=(-2, -1)).max()
            ),
        }


def fit_projection(vertices, xy):
    """Fit an annotation-only projective camera in the diagnostic's image units."""
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)

    if len(vertices) != len(xy) or len(vertices) < 6:
        raise ValueError("Projection fitting requires matched XYZ and XY arrays")

    if not np.isfinite(vertices).all() or not np.isfinite(xy).all():
        raise ValueError("Projection fitting requires finite coordinates")

    homogeneous = np.column_stack((vertices, np.ones(len(vertices))))
    design = np.zeros((2 * len(vertices), 11))
    design[::2, :4] = homogeneous
    design[1::2, 4:8] = homogeneous
    design[::2, 8:] = -xy[:, :1] * vertices
    design[1::2, 8:] = -xy[:, 1:] * vertices
    coefficients, _, _, _ = lstsq(design, xy.ravel(), cond=1e-12)
    projection = np.zeros((3, 4))
    projection[:2] = coefficients[:8].reshape(2, 4)
    projection[2, :3] = coefficients[8:]
    projection[2, 3] = 1
    return projection


def project_vertices(vertices, projection):
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    projected = np.column_stack((vertices, np.ones(len(vertices)))) @ projection.T
    depths = projected[:, 2]

    if not np.isfinite(projected).all() or (np.abs(depths) < 1e-12).any():
        raise ValueError("A reconstructed sheet crosses its projective horizon")

    return projected[:, :2] / depths[:, None], depths > 0
