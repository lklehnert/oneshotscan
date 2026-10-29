"""Exactly labeled image-plane warps for geometry-training compositions."""

from dataclasses import dataclass

import cv2
import numpy as np


POLICIES = {"none", "projective", "projective-hinges"}


def validate_policy(policy, split):
    if policy not in POLICIES:
        raise ValueError("Unknown source-image warp policy")

    if policy != "none" and split != "train":
        raise ValueError("Source-image warps are restricted to the training split")


def perspective_points(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1)
    projected = homogeneous @ matrix.T
    denominator = projected[..., 2:]

    if not np.isfinite(projected).all() or np.any(np.abs(denominator) < 1e-9):
        raise ValueError("Source-image warp crosses a projective pole")

    return projected[..., :2] / denominator


@dataclass(frozen=True)
class HingeShear:
    normal: np.ndarray
    offset: float
    slope: float

    def apply(self, points, *, inverse=False):
        tangent = np.array([-self.normal[1], self.normal[0]])
        distance = (points - 0.5) @ self.normal - self.offset
        displacement = self.slope * np.abs(distance)[..., None] * tangent

        # Translation along the hinge leaves its signed normal distance intact.
        if inverse:
            return points - displacement

        return points + displacement


@dataclass(frozen=True)
class SourceImageWarp:
    homography: np.ndarray
    hinges: tuple[HingeShear, ...]
    placement: np.ndarray

    def forward(self, unit_points):
        points = perspective_points(unit_points, self.homography)

        for hinge in self.hinges:
            points = hinge.apply(points)

        return perspective_points(points, self.placement)

    def inverse(self, unit_points):
        points = perspective_points(unit_points, np.linalg.inv(self.placement))

        for hinge in reversed(self.hinges):
            points = hinge.apply(points, inverse=True)

        return perspective_points(points, np.linalg.inv(self.homography))


def sample_source_warp(mask, xy, rng, policy):
    """Keep the complete labeled foreground inside the augmented image frame."""
    validate_policy(policy, "train")

    if policy == "none":
        raise ValueError("Sampling a source-image warp requires an active policy")

    height, width = mask.shape
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        raise ValueError("Source-image warp requires a visible foreground")

    scale = np.array([width, height], dtype=np.float64)
    border = np.concatenate(contours).reshape(-1, 2)
    support = np.concatenate((border, np.asarray(xy).reshape(-1, 2))) / scale

    if not np.isfinite(support).all():
        raise ValueError("Source-image warp requires finite coordinates")

    angle = rng.uniform(-0.22, 0.22)
    cosine, sine = np.cos(angle), np.sin(angle)
    stretch = rng.uniform(0.88, 1.12, 2)
    projective = rng.uniform(-0.18, 0.18, 2)
    centered = np.array(
        [
            [stretch[0] * cosine, -stretch[1] * sine, 0],
            [stretch[0] * sine, stretch[1] * cosine, 0],
            [projective[0], projective[1], 1],
        ],
        dtype=np.float64,
    )
    center = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    homography = center @ centered @ np.linalg.inv(center)
    hinges = []

    if policy == "projective-hinges":
        for _ in range(int(rng.integers(1, 3))):
            angle = rng.uniform(-np.pi, np.pi)
            hinges.append(
                HingeShear(
                    normal=np.array([np.cos(angle), np.sin(angle)]),
                    offset=float(rng.uniform(-0.2, 0.2)),
                    slope=float(rng.uniform(-0.45, 0.45)),
                )
            )

    unplaced = SourceImageWarp(homography, tuple(hinges), np.eye(3))
    transformed = unplaced.forward(support)
    lower = transformed.min(axis=0)
    extent = transformed.max(axis=0) - lower

    if not np.isfinite(extent).all() or extent.min() < 1e-6:
        raise ValueError("Source-image warp requires nondegenerate foreground")

    occupancy = rng.uniform(0.78, 0.96)
    factor = occupancy / extent.max()
    free = 0.98 - extent * factor
    translation = 0.01 + rng.uniform(0, free) - lower * factor
    placement = np.array(
        [[factor, 0, translation[0]], [0, factor, translation[1]], [0, 0, 1]]
    )

    return SourceImageWarp(homography, tuple(hinges), placement)


def remap_composition(image, mask, xy, geometry, warp):
    height, width = mask.shape
    vertical, horizontal = np.mgrid[:height, :width]
    scale = np.array([width, height], dtype=np.float64)
    destination = np.stack((horizontal, vertical), axis=-1) / scale
    source = (warp.inverse(destination) * scale).astype(np.float32)
    map_x, map_y = source[..., 0], source[..., 1]
    background = (
        np.median(image[mask <= 0], axis=0) if np.any(mask <= 0) else np.zeros(3)
    )

    warped_image = cv2.remap(
        image,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(map(float, background)),
    )
    warped_mask = cv2.remap(mask.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR)
    warped_xy = (warp.forward(np.asarray(xy) / scale) * scale).astype(np.float32)
    warped_geometry = None

    if geometry is not None:
        warped_geometry = {}

        for name, value in geometry.items():
            remapped = cv2.remap(
                value.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR
            )

            if name == "support" or value.dtype == np.bool_:
                remapped = remapped >= 1.0 - 1e-6

            warped_geometry[name] = remapped

    return warped_image, warped_mask, warped_xy, warped_geometry


def augment_composition(image, mask, xy, geometry, rng, policy):
    """Warp photo pixels and source coordinates together; preserve material IDs."""
    warp = sample_source_warp(mask, xy, rng, policy)

    return remap_composition(image, mask, xy, geometry, warp)
