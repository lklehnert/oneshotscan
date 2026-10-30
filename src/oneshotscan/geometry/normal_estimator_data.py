"""Train-only physical targets for the newly initialized normal/camera model."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import rq
import torch

from oneshotscan.geometry.normal_surface import (
    camera_rays,
    fit_label_camera,
    surface_normals,
)


@dataclass(frozen=True)
class NormalTargetCache:
    projections: tuple[np.ndarray, ...]
    world_normals: tuple[np.ndarray, ...]
    camera_diagnostics: tuple[dict, ...]


def prepare_normal_targets(pages):
    if pages.split != "train":
        raise ValueError("Physical normal training targets require the training split")

    projections = []
    normals = []
    diagnostics = []

    for entry, sample in zip(pages.entries, pages.samples, strict=True):
        camera = fit_label_camera(
            sample["xyz"].reshape(-1, 3), sample["xy"].reshape(-1, 2)
        )

        if camera.positive_depth_fraction < 1:
            raise ValueError(f"Nonphysical training camera for {entry['id']}")

        projections.append(camera.projection)
        normals.append(surface_normals(sample["xyz"]).reshape(-1, 3))
        diagnostics.append(
            {
                "id": entry["id"],
                "reprojection_cache_px_median": float(
                    np.median(camera.reprojection_errors)
                ),
                "reprojection_cache_px_p95": float(
                    np.quantile(camera.reprojection_errors, 0.95)
                ),
                "reprojection_cache_px_maximum": float(
                    camera.reprojection_errors.max()
                ),
                "world_thickness_ratio": camera.world_thickness_ratio,
            }
        )

    return NormalTargetCache(tuple(projections), tuple(normals), tuple(diagnostics))


def transformed_camera_targets(
    projection, world_normals, base_xy, augmented_xy, image_hw
):
    """Follow the composition's image affine, preserving physical normal labels."""
    base = np.asarray(base_xy, dtype=np.float64).reshape(-1, 2)
    augmented = np.asarray(augmented_xy, dtype=np.float64).reshape(-1, 2)
    design = np.column_stack((base, np.ones(len(base))))
    coefficients, _, _, _ = np.linalg.lstsq(design, augmented, rcond=None)
    residual = np.linalg.norm(design @ coefficients - augmented, axis=-1)

    if residual.max() > 1e-3:
        raise ValueError("Normal training composition is not a single camera affine")

    affine = np.vstack((coefficients.T, [0, 0, 1]))
    transformed_projection = affine @ projection

    if np.linalg.det(transformed_projection[:, :3]) < 0:
        transformed_projection *= -1

    intrinsics, rotation = rq(transformed_projection[:, :3])
    sign = np.diag(np.where(np.diag(intrinsics) < 0, -1.0, 1.0))
    intrinsics = intrinsics @ sign
    rotation = sign @ rotation
    intrinsics /= intrinsics[2, 2]
    normals = np.asarray(world_normals) @ rotation.T
    rays = camera_rays(augmented, intrinsics)
    facing = np.sum(normals * rays, axis=-1)
    normals = np.where(facing[:, None] > 0, -normals, normals)
    height, width = image_hw
    parameters = np.array(
        [
            np.log(intrinsics[0, 0] / width),
            np.log(intrinsics[1, 1] / height),
            intrinsics[0, 2] / (width - 1),
            intrinsics[1, 2] / (height - 1),
            intrinsics[0, 1] / width,
        ],
        dtype=np.float32,
    )
    inside = (augmented >= 0).all(axis=-1) & (augmented <= [width - 1, height - 1]).all(
        axis=-1
    )
    queries = augmented / [width - 1, height - 1] * 2 - 1
    return {
        "normals": normals.astype(np.float32),
        "camera_parameters": parameters,
        "query_xy_normalized": queries.astype(np.float32),
        "normal_weight": inside.astype(np.float32),
    }


def normal_training_batch(pages, cache, indices, *, input_size=640):
    if (
        pages.split != "train"
        or len(cache.projections) != len(pages)
        or not indices
        or input_size < 32
    ):
        raise ValueError(
            "Normal batches require matched training pages and target cache"
        )

    photos = []
    targets = []
    identifiers = []

    for index in indices:
        photo, mask, xy = pages.composition(index)
        target = transformed_camera_targets(
            cache.projections[index],
            cache.world_normals[index],
            pages.samples[index]["xy"],
            xy,
            photo.shape[:2],
        )
        photos.append(
            torch.from_numpy(
                cv2.resize(
                    photo, (input_size, input_size), interpolation=cv2.INTER_AREA
                )
                .transpose(2, 0, 1)
                .copy()
            )
        )
        target["foreground"] = cv2.resize(
            mask, (input_size, input_size), interpolation=cv2.INTER_AREA
        )[None].astype(np.float32)
        targets.append(target)
        identifiers.append(pages.entries[index]["id"])

    stacked = {
        key: torch.from_numpy(np.stack([target[key] for target in targets]))
        for key in targets[0]
    }
    return torch.stack(photos), stacked, tuple(identifiers)
