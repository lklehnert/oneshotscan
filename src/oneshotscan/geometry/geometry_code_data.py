"""Geometry-only Doc3D/UVDoc labels for discrete-representation controls."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path


def geometry_code_target(xy, xyz, source_hw, grid_hw, *, affine=None):
    """Canonicalize a complete labeled page and preserve its four endpoints."""
    xy = np.asarray(xy, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 2
        or xyz.ndim != 3
        or xyz.shape[-1] != 3
        or min(xyz.shape[:2]) < 2
        or not np.isfinite(xy).all()
        or not np.isfinite(xyz).all()
        or len(source_hw) != 2
        or any(type(size) is not int or size < 2 for size in source_hw)
        or len(grid_hw) != 2
        or any(type(size) is not int or size < 2 for size in grid_hw)
    ):
        raise ValueError(
            "Finite geometry labels and explicit source/grid frames are required"
        )

    if affine is not None:
        affine = np.asarray(affine, dtype=np.float64)

        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError(
                "The geometry augmentation must be a finite photo-space affine"
            )

        if np.linalg.det(affine[:, :2]) <= 0:
            raise ValueError("Geometry augmentation must preserve source orientation")

        xy = xy @ affine[:, :2].T + affine[:, 2]

    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    xy = np.rot90(xy, origin).copy()
    xyz = np.rot90(xyz, origin).copy()
    width, height = material_dimensions(xyz)

    if not np.isfinite(width) or not np.isfinite(height) or min(width, height) <= 0:
        raise ValueError("Material labels must define a finite positive page aspect")

    normalizer = np.asarray(source_hw[::-1], dtype=np.float64) - 1
    normalized = xy / normalizer * 2 - 1
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1).copy()).float()[None]
    resized = F.interpolate(tensor, size=grid_hw, mode="bilinear", align_corners=True)[
        0
    ]
    return resized, float(np.log(width / height)), origin


def geometry_code_affine(source_hw, rng):
    """Sample a recorded image-plane augmentation, without inventing paper shapes."""
    source_hw = tuple(source_hw)
    angle = int(rng.integers(4)) * np.pi / 2 + float(rng.uniform(-0.12, 0.12))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    scale = np.diag(rng.uniform(0.65, 1.02, 2))
    matrix = scale @ rotation
    center = (np.asarray(source_hw[::-1], dtype=float) - 1) / 2
    translation = rng.uniform(-0.04, 0.04, 2) * np.asarray(source_hw[::-1])
    offset = center - matrix @ center + translation
    return np.column_stack((matrix, offset))


class GeometryCodePages:
    """Read and verify annotation arrays; never decode the cached RGB images."""

    def __init__(self, manifest, split, *, grid_hw=(177, 121)):
        if split not in {"train", "validation"}:
            raise ValueError(
                "Geometry representation controls require an explicit split"
            )

        self.manifest = Path(manifest)
        payload = load_rgb_manifest(self.manifest)
        self.manifest_sha256 = file_hash(self.manifest)
        self.source_hw = tuple(payload.get("input_hw", (320, 320)))
        self.grid_hw = tuple(grid_hw)
        self.split = split
        self.entries = [
            entry for entry in payload["samples"] if entry["split"] == split
        ]
        self.samples = []

        if (
            len(self.source_hw) != 2
            or any(type(size) is not int or size < 32 for size in self.source_hw)
            or len(self.grid_hw) != 2
            or any(type(size) is not int or size < 9 for size in self.grid_hw)
            or not self.entries
        ):
            raise ValueError(
                "Representation labels need a valid populated source/grid frame"
            )

        for entry in self.entries:
            if entry["source_dataset"] not in {"doc3d", "uvdoc-raw"}:
                raise ValueError(
                    "Only provenance-checked Doc3D and UVDoc labels are permitted"
                )

            path = safe_path(self.manifest.parent, entry["path"])

            if file_hash(path) != entry["sha256"]:
                raise ValueError("Prepared geometry annotation hash has changed")

            with np.load(path, allow_pickle=False) as arrays:
                sample = {name: arrays[name].copy() for name in ("xy", "xyz")}

            geometry_code_target(
                sample["xy"], sample["xyz"], self.source_hw, self.grid_hw
            )
            self.samples.append(sample)

        self.training_ids = sorted(
            entry["id"] for entry in payload["samples"] if entry["split"] == "train"
        )
        self.validation_ids = sorted(
            entry["id"]
            for entry in payload["samples"]
            if entry["split"] == "validation"
        )

        if set(self.training_ids) & set(self.validation_ids):
            raise ValueError(
                "Representation training and validation identities must be disjoint"
            )

    def __len__(self):
        return len(self.entries)

    def batch(self, indices, *, rng=None, augment=False):
        if not indices or any(index < 0 or index >= len(self) for index in indices):
            raise ValueError(
                "Representation batches require valid nonempty sample indices"
            )

        if augment and (self.split != "train" or rng is None):
            raise ValueError("Random geometry augmentation is restricted to training")

        targets = []
        aspects = []
        identifiers = []

        for index in indices:
            sample = self.samples[index]
            affine = geometry_code_affine(self.source_hw, rng) if augment else None
            target, aspect, _ = geometry_code_target(
                sample["xy"],
                sample["xyz"],
                self.source_hw,
                self.grid_hw,
                affine=affine,
            )
            targets.append(target)
            aspects.append(aspect)
            identifiers.append(self.entries[index]["id"])

        return {
            "geometry": torch.stack(targets),
            "log_aspect": torch.tensor(aspects, dtype=torch.float32),
            "identifiers": tuple(identifiers),
        }
