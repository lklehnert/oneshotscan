"""Small perspective-correct CPU mesh renderer for supervised marker synthesis."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from oneshotscan.geometry.camera import Camera


@dataclass(frozen=True)
class Mesh:
    xyz: NDArray
    uv: NDArray
    triangles: NDArray

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=float)
        uv = np.asarray(self.uv, dtype=float)
        triangles = np.asarray(self.triangles, dtype=np.int64)

        if xyz.ndim != 2 or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2):
            raise ValueError("Mesh vertices must be (N, 3) with (N, 2) material UVs")

        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("Triangles must have shape (F, 3)")

        if not np.isfinite(xyz).all() or not np.isfinite(uv).all():
            raise ValueError("Mesh coordinates must be finite")

        if np.any((triangles < 0) | (triangles >= len(xyz))):
            raise ValueError("Triangle references an absent vertex")

        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "uv", uv)
        object.__setattr__(self, "triangles", triangles)


@dataclass(frozen=True)
class Raster:
    uv: NDArray
    xyz: NDArray
    depth: NDArray
    normals: NDArray
    valid: NDArray


def rasterize(mesh: Mesh, camera: Camera) -> Raster:
    """Rasterize integer-centered pixels, without near-plane clipping.

    Faces intersecting or behind the near plane are discarded. Paper synthesis
    keeps the entire mesh in front of that plane.
    """
    height, width = camera.image_hw
    projected, vertex_depth = camera.project(mesh.xyz)
    uv = np.full((height, width, 2), np.nan, dtype=np.float32)
    xyz = np.full((height, width, 3), np.nan, dtype=np.float32)
    depth = np.full((height, width), np.inf, dtype=np.float32)
    normals = np.zeros((height, width, 3), dtype=np.float32)

    for face in mesh.triangles:
        face_depth = vertex_depth[face]

        if np.any(face_depth <= 1e-6):
            continue

        points = projected[face]
        minimum = np.maximum(np.ceil(points.min(axis=0)).astype(int), 0)
        maximum = np.minimum(
            np.floor(points.max(axis=0)).astype(int), [width - 1, height - 1]
        )

        if np.any(maximum < minimum):
            continue

        first, second, third = points
        denominator = (second[1] - third[1]) * (first[0] - third[0]) + (
            third[0] - second[0]
        ) * (first[1] - third[1])

        if abs(denominator) < 1e-12:
            continue

        x, y = np.meshgrid(
            np.arange(minimum[0], maximum[0] + 1),
            np.arange(minimum[1], maximum[1] + 1),
        )
        weight_a = (
            (second[1] - third[1]) * (x - third[0])
            + (third[0] - second[0]) * (y - third[1])
        ) / denominator
        weight_b = (
            (third[1] - first[1]) * (x - third[0])
            + (first[0] - third[0]) * (y - third[1])
        ) / denominator
        weights = np.stack((weight_a, weight_b, 1.0 - weight_a - weight_b), axis=-1)
        inside = np.all(weights >= -1e-7, axis=-1)
        reciprocal = weights / face_depth
        total_reciprocal = reciprocal.sum(axis=-1)
        candidate_depth = 1.0 / np.maximum(total_reciprocal, 1e-12)
        region = np.s_[minimum[1] : maximum[1] + 1, minimum[0] : maximum[0] + 1]
        replace = inside & (candidate_depth < depth[region])
        perspective_weights = reciprocal / np.maximum(
            total_reciprocal[..., None], 1e-12
        )
        face_normal = np.cross(
            mesh.xyz[face[1]] - mesh.xyz[face[0]],
            mesh.xyz[face[2]] - mesh.xyz[face[0]],
        )
        face_normal = face_normal / max(np.linalg.norm(face_normal), 1e-12)

        depth[region][replace] = candidate_depth[replace]
        uv[region][replace] = (perspective_weights @ mesh.uv[face])[replace]
        xyz[region][replace] = (perspective_weights @ mesh.xyz[face])[replace]
        normals[region][replace] = face_normal

    return Raster(uv, xyz, depth, normals, np.isfinite(depth))


def sample_texture(texture: NDArray, uv: NDArray) -> NDArray:
    texture = np.asarray(texture, dtype=np.float32)
    height, width = texture.shape[:2]
    map_xy = np.nan_to_num(uv, nan=-2.0).astype(np.float32)
    map_xy = map_xy * np.array([width - 1, height - 1], dtype=np.float32)
    return cv2.remap(
        texture,
        map_xy[..., 0],
        map_xy[..., 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(1.0, 1.0, 1.0),
    )


def intersect_mesh(
    mesh: Mesh,
    origin: NDArray,
    directions: NDArray,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the nearest positive Moller-Trumbore intersection for each ray."""
    directions = np.asarray(directions, dtype=float)

    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError("Ray directions must have shape (N, 3)")

    triangles = mesh.xyz[mesh.triangles]
    edge_a = triangles[:, 1] - triangles[:, 0]
    edge_b = triangles[:, 2] - triangles[:, 0]
    delta = np.asarray(origin, dtype=float) - triangles[:, 0]
    hit_xyz = np.full((len(directions), 3), np.nan)
    hit_uv = np.full((len(directions), 2), np.nan)
    hit_distance = np.full(len(directions), np.inf)

    for start in range(0, len(directions), 64):
        rays = directions[start : start + 64]
        cross_a = np.cross(rays[:, None, :], edge_b)
        determinant = np.sum(edge_a * cross_a, axis=-1)
        safe_determinant = np.where(abs(determinant) > 1e-12, determinant, np.nan)
        weight_b = np.sum(delta * cross_a, axis=-1) / safe_determinant
        cross_b = np.cross(delta, edge_a)
        weight_c = np.sum(rays[:, None, :] * cross_b, axis=-1) / safe_determinant
        distance = np.sum(edge_b * cross_b, axis=-1) / safe_determinant
        valid = (
            (weight_b >= -1e-8)
            & (weight_c >= -1e-8)
            & (weight_b + weight_c <= 1.0 + 1e-8)
            & (distance > 1e-8)
            & np.isfinite(distance)
        )
        distance = np.where(valid, distance, np.inf)
        face_index = np.argmin(distance, axis=1)
        local_index = np.arange(len(rays))
        nearest = distance[local_index, face_index]
        present = np.isfinite(nearest)
        selected = np.stack(
            (
                1.0
                - weight_b[local_index, face_index]
                - weight_c[local_index, face_index],
                weight_b[local_index, face_index],
                weight_c[local_index, face_index],
            ),
            axis=-1,
        )
        destination = np.arange(start, start + len(rays))[present]
        selected_faces = mesh.triangles[face_index[present]]

        hit_xyz[destination] = origin + nearest[present, None] * rays[present]
        hit_uv[destination] = np.sum(
            selected[present, :, None] * mesh.uv[selected_faces], axis=1
        )
        hit_distance[destination] = nearest[present]

    return hit_xyz, hit_uv, hit_distance
