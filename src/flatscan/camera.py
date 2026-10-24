"""Undistorted pinhole cameras and calibrated structured-light triangulation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Camera:
    intrinsics: NDArray
    rotation: NDArray
    translation: NDArray
    image_hw: tuple[int, int]

    def __post_init__(self) -> None:
        intrinsics = np.asarray(self.intrinsics, dtype=float)
        rotation = np.asarray(self.rotation, dtype=float)
        translation = np.asarray(self.translation, dtype=float)

        if intrinsics.shape != (3, 3) or rotation.shape != (3, 3):
            raise ValueError("Intrinsics and rotation must be 3 by 3")

        if translation.shape != (3,):
            raise ValueError("Translation must have three entries")

        if not all(np.isfinite(x).all() for x in (intrinsics, rotation, translation)):
            raise ValueError("Camera parameters must be finite")

        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError("Camera rotation must be orthonormal")

        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
            raise ValueError("Camera rotation must preserve handedness")

        if (
            intrinsics[0, 0] <= 0.0
            or intrinsics[1, 1] <= 0.0
            or not np.allclose(intrinsics[2], [0, 0, 1])
            or min(self.image_hw) <= 0
        ):
            raise ValueError("Invalid pinhole intrinsics or image dimensions")

        object.__setattr__(self, "intrinsics", intrinsics.copy())
        object.__setattr__(self, "rotation", rotation.copy())
        object.__setattr__(self, "translation", translation.copy())

    def project(self, xyz: NDArray) -> tuple[NDArray, NDArray]:
        camera_xyz = np.asarray(xyz, dtype=float) @ self.rotation.T
        camera_xyz = camera_xyz + self.translation
        homogeneous = camera_xyz @ self.intrinsics.T
        depth = camera_xyz[..., 2]
        denominator = np.where(depth > 1e-9, homogeneous[..., 2], np.nan)
        return homogeneous[..., :2] / denominator[..., None], depth

    def rays(self, xy: NDArray) -> tuple[NDArray, NDArray]:
        xy = np.asarray(xy, dtype=float)
        homogeneous = np.concatenate((xy, np.ones((*xy.shape[:-1], 1))), axis=-1)
        direction = homogeneous @ np.linalg.inv(self.intrinsics).T @ self.rotation
        direction = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
        origin = -self.rotation.T @ self.translation
        return origin, direction

    def to_dict(self) -> dict:
        return {
            "intrinsics": self.intrinsics.tolist(),
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "image_hw": list(self.image_hw),
        }

    @classmethod
    def from_dict(cls, value: dict) -> "Camera":
        return cls(
            np.asarray(value["intrinsics"]),
            np.asarray(value["rotation"]),
            np.asarray(value["translation"]),
            tuple(value["image_hw"]),
        )


@dataclass(frozen=True)
class Triangulation:
    xyz: NDArray
    valid: NDArray
    reprojection_px: NDArray
    ray_gap: NDArray
    angle_deg: NDArray


def triangulate(
    camera: Camera,
    projector: Camera,
    camera_xy: NDArray,
    projector_xy: NDArray,
    *,
    min_angle_deg: float = 1.0,
    max_reprojection_px: float = 2.0,
    max_ray_gap: float = 0.005,
) -> Triangulation:
    """Intersect identified camera/projector rays; units match the calibration."""
    camera_xy = np.asarray(camera_xy, dtype=float)
    projector_xy = np.asarray(projector_xy, dtype=float)

    if camera_xy.shape != projector_xy.shape or camera_xy.ndim != 2:
        raise ValueError("Correspondences must have equal (N, 2) shapes")

    if camera_xy.shape[1] != 2:
        raise ValueError("Correspondences must be in x,y order")

    if min_angle_deg <= 0 or max_reprojection_px <= 0 or max_ray_gap <= 0:
        raise ValueError("Triangulation thresholds must be positive")

    origin_a, rays_a = camera.rays(camera_xy)
    origin_b, rays_b = projector.rays(projector_xy)
    cosine = np.sum(rays_a * rays_b, axis=-1)
    sine_squared = 1.0 - cosine**2
    displacement = origin_b - origin_a
    along_a = rays_a @ displacement
    along_b = rays_b @ displacement
    safe_denominator = np.maximum(sine_squared, 1e-12)
    distance_a = (along_a - cosine * along_b) / safe_denominator
    distance_b = (cosine * along_a - along_b) / safe_denominator
    point_a = origin_a + distance_a[:, None] * rays_a
    point_b = origin_b + distance_b[:, None] * rays_b
    xyz = 0.5 * (point_a + point_b)
    ray_gap = np.linalg.norm(point_a - point_b, axis=-1)
    angle_deg = np.degrees(np.arccos(np.clip(np.abs(cosine), 0.0, 1.0)))

    projected_a, depth_a = camera.project(xyz)
    projected_b, depth_b = projector.project(xyz)
    reprojection = np.maximum(
        np.linalg.norm(projected_a - camera_xy, axis=-1),
        np.linalg.norm(projected_b - projector_xy, axis=-1),
    )
    valid = (
        np.isfinite(xyz).all(axis=-1)
        & (distance_a > 0.0)
        & (distance_b > 0.0)
        & (depth_a > 0.0)
        & (depth_b > 0.0)
        & (angle_deg >= min_angle_deg)
        & (ray_gap <= max_ray_gap)
        & (reprojection <= max_reprojection_px)
    )
    xyz[~valid] = np.nan
    return Triangulation(xyz, valid, reprojection, ray_gap, angle_deg)
