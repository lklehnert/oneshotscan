"""Shared training targets for the fresh geometry-flow and patch-energy trials."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.geometry.flow_matching import normalized_source_xy


@dataclass(frozen=True)
class GeometryTrainingBatch:
    photo: torch.Tensor
    xy: torch.Tensor
    log_aspect: torch.Tensor
    identifiers: tuple[str, ...]

    def to(self, device):
        return GeometryTrainingBatch(
            self.photo.to(device),
            self.xy.to(device),
            self.log_aspect.to(device),
            self.identifiers,
        )


def geometry_training_batch(pages, indices, *, input_size=640, grid_hw=(177, 121)):
    """Construct supervised targets; callers must keep these outside inference."""
    if (
        pages.split != "train"
        or not indices
        or not isinstance(input_size, int)
        or input_size < 32
        or len(grid_hw) != 2
        or min(grid_hw) < 2
    ):
        raise ValueError(
            "New-method training batches require the training split and valid shapes"
        )

    images = []
    maps = []
    aspects = []
    identifiers = []

    for index in indices:
        image, _, xy = pages.composition(index)
        corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
        origin = int(np.argmin(corners.sum(axis=-1)))
        xy = np.rot90(xy, origin).copy()
        xyz = np.rot90(pages.samples[index]["xyz"], origin).copy()
        width, height = material_dimensions(xyz)

        if (
            not np.isfinite(image).all()
            or not np.isfinite(xy).all()
            or not np.isfinite(width)
            or not np.isfinite(height)
            or min(width, height) <= 0
        ):
            raise ValueError(
                "Training requires finite complete geometry and positive aspect"
            )

        source_hw = image.shape[:2]
        resized = cv2.resize(
            image, (input_size, input_size), interpolation=cv2.INTER_AREA
        )
        images.append(
            torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).float()
        )
        normalized = normalized_source_xy(torch.from_numpy(xy).float(), source_hw)
        normalized = normalized.permute(2, 0, 1)[None]
        maps.append(
            F.interpolate(
                normalized, size=grid_hw, mode="bilinear", align_corners=True
            )[0]
        )
        aspects.append(float(np.log(width / height)))
        identifiers.append(pages.entries[index]["id"])

    return GeometryTrainingBatch(
        torch.stack(images),
        torch.stack(maps),
        torch.tensor(aspects, dtype=torch.float32),
        tuple(identifiers),
    )
