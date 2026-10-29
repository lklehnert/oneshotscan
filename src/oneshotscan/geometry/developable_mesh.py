"""Perspective projection of a triangulated sheet with a rectangular metric."""

from dataclasses import dataclass

import numpy as np


def material_lattice(output_hw):
    if len(output_hw) != 2 or any(
        not isinstance(size, (int, np.integer)) or size < 2 for size in output_hw
    ):
        raise ValueError("A material lattice needs two integer dimensions >=2")

    v, u = np.meshgrid(
        np.linspace(0, 1, output_hw[0]),
        np.linspace(0, 1, output_hw[1]),
        indexing="ij",
    )
    return np.stack((u, v), axis=-1)


def mesh_structure(mesh_hw):
    """Use one shared material diagonal per cell and list physical hinge pairs."""
    rows, columns = mesh_hw
    material_lattice(mesh_hw)
    index = np.arange(rows * columns).reshape(rows, columns)
    top_left = index[:-1, :-1].ravel()
    top_right = index[:-1, 1:].ravel()
    bottom_left = index[1:, :-1].ravel()
    bottom_right = index[1:, 1:].ravel()
    first = np.stack((top_left, top_right, bottom_right), axis=-1)
    second = np.stack((top_left, bottom_right, bottom_left), axis=-1)
    faces = np.stack((first, second), axis=1).reshape(-1, 3)
    owners = {}

    for face_index, face in enumerate(faces):
        for start, stop in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((int(face[start]), int(face[stop]))))
            owners.setdefault(edge, []).append(face_index)

    edges = np.array(sorted(owners), dtype=np.int64)
    hinges = np.array(
        [owners[tuple(edge)] for edge in edges if len(owners[tuple(edge)]) == 2],
        dtype=np.int64,
    )
    return faces, edges, hinges


def triangular_surface(vertices, uv):
    """Interpolate in 3D before camera projection, including exact material edges."""
    vertices = np.asarray(vertices, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)

    if (
        vertices.ndim != 3
        or vertices.shape[-1] != 3
        or min(vertices.shape[:2]) < 2
        or uv.shape[-1:] != (2,)
        or not np.isfinite(vertices).all()
        or not np.isfinite(uv).all()
        or np.any((uv < 0) | (uv > 1))
    ):
        raise ValueError(
            "Finite mesh vertices and material coordinates in [0,1] required"
        )

    scale = np.asarray(vertices.shape[1::-1]) - 1
    position = uv * scale
    origin = np.minimum(np.floor(position).astype(np.int64), scale - 1)
    fraction = position - origin
    column, row = origin[..., 0], origin[..., 1]
    u, v = fraction[..., 0, None], fraction[..., 1, None]
    top_left = vertices[row, column]
    top_right = vertices[row, column + 1]
    bottom_left = vertices[row + 1, column]
    bottom_right = vertices[row + 1, column + 1]
    upper = top_left * (1 - u) + top_right * (u - v) + bottom_right * v
    lower = top_left * (1 - v) + bottom_right * u + bottom_left * (v - u)
    return np.where(u >= v, upper, lower)


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _boundary_is_simple(perimeter):
    starts = perimeter
    stops = np.roll(perimeter, -1, axis=0)
    count = len(starts)
    tolerance = 1e-9

    for first in range(count):
        for second in range(first + 2, count):
            if first == 0 and second == count - 1:
                continue

            a, b = starts[first], stops[first]
            c, d = starts[second], stops[second]

            if np.any(np.maximum(a, b) < np.minimum(c, d) - tolerance) or np.any(
                np.maximum(c, d) < np.minimum(a, b) - tolerance
            ):
                continue

            direction_a, direction_b = b - a, d - c
            denominator = _cross(direction_a, direction_b)

            if abs(denominator) <= tolerance:
                if abs(_cross(c - a, direction_a)) <= tolerance:
                    return False

                continue

            first_fraction = _cross(c - a, direction_b) / denominator
            second_fraction = _cross(c - a, direction_a) / denominator

            if (
                -tolerance <= first_fraction <= 1 + tolerance
                and -tolerance <= second_fraction <= 1 + tolerance
            ):
                return False

    return True


@dataclass(frozen=True)
class SheetMeshCamera:
    """Camera-coordinate vertices, inferred focal length and unit-width metric."""

    vertices: np.ndarray
    focal: float
    height: float
    image_hw: tuple[int, int]

    def __post_init__(self):
        vertices = np.asarray(self.vertices)

        if (
            vertices.ndim != 3
            or vertices.shape[-1] != 3
            or min(vertices.shape[:2]) < 2
            or not np.isfinite(vertices).all()
            or vertices[..., 2].min() <= 1e-6
            or not np.isfinite(self.focal)
            or self.focal <= 0
            or not np.isfinite(self.height)
            or not 0.05 <= self.height <= 20
            or len(self.image_hw) != 2
            or any(type(size) is not int or size < 16 for size in self.image_hw)
        ):
            raise ValueError(
                "A finite positive-depth sheet and valid camera are required"
            )

    def surface(self, uv):
        return triangular_surface(self.vertices, uv)

    def project(self, uv):
        vertices = self.surface(uv)
        center = (np.asarray(self.image_hw[::-1]) - 1) / 2
        return vertices[..., :2] / vertices[..., 2:] * self.focal + center

    def grid(self, output_hw):
        return self.project(material_lattice(output_hw))

    def topology(self):
        """Check the actual projective triangles and simple boundary of this disk."""
        projected = self.grid(self.vertices.shape[:2])
        faces, _, _ = mesh_structure(self.vertices.shape[:2])
        triangles = projected.reshape(-1, 2)[faces]
        signed_area = (
            _cross(
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 0],
            )
            / 2
        )
        perimeter = np.concatenate(
            (
                projected[0],
                projected[1:, -1],
                projected[-1, -2::-1],
                projected[-2:0:-1, 0],
            )
        )
        positive = signed_area > 1e-8
        simple = _boundary_is_simple(perimeter)
        result = {
            "triangles": len(triangles),
            "positive_triangle_fraction": float(positive.mean()),
            "minimum_projected_triangle_area_px2": float(signed_area.min()),
            "simple_boundary": simple,
            "positive_depth": True,
            "validation": "oriented projective triangles and a simple disk boundary",
        }

        if not positive.all() or not simple:
            raise ValueError(
                "The triangulated sheet has projected foldover or a crossing boundary"
            )

        return result

    def metric_errors(self):
        _, edges, _ = mesh_structure(self.vertices.shape[:2])
        vertices = np.asarray(self.vertices).reshape(-1, 3)
        material = material_lattice(self.vertices.shape[:2]).reshape(-1, 2)
        material = material * [1, self.height]
        actual = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=-1)
        expected = np.linalg.norm(
            material[edges[:, 1]] - material[edges[:, 0]], axis=-1
        )
        return actual / expected - 1
