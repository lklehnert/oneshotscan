"""Foreground-aligned RGB inputs and annotation-only image-to-paper supervision."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.geometry.compact_grid import canonical_shape
from oneshotscan.geometry.resample import bilinear_samples


def foreground_supervision(
    rgb,
    boundary,
    material_uv,
    label_support,
    xy,
    xyz,
    *,
    input_size=256,
):
    """Crop inputs from the supplied boundary; use annotations only for targets."""
    prepared = isolate_foreground(rgb, boundary, input_size=input_size)
    height, width = prepared.mask.shape
    row, column = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    coordinates = np.stack((column, row, np.ones_like(row)), axis=-1)
    coordinates = coordinates @ prepared.unit_to_photo.T
    coordinates = coordinates[..., :2] / coordinates[..., 2:]
    uv, inside = bilinear_samples(material_uv, coordinates)
    support, _ = bilinear_samples(
        np.asarray(label_support, dtype=np.float32), coordinates
    )
    support = inside & (support >= 1 - 1e-6) & prepared.mask
    corners = np.asarray(xy)[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=1)))

    for _ in range(origin):
        uv = np.stack((uv[..., 1], 1 - uv[..., 0]), axis=-1)

    if not np.isfinite(uv[support]).all() or int(support.sum()) < 64:
        raise ValueError("Insufficient finite visible material-coordinate supervision")

    uv[~support] = 0
    raw = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)

    def canonical_grid(values):
        values = torch.from_numpy(np.asarray(values, dtype=np.float32).copy())
        values = values.permute(2, 0, 1)[None]
        resized = F.interpolate(
            values, size=(89, 61), mode="bilinear", align_corners=True
        )
        return resized[0].permute(1, 2, 0).contiguous()

    canonical_xy = canonical_grid(np.rot90(xy, origin))
    canonical_xyz = canonical_grid(canonical_shape(np.rot90(xyz, origin)))
    return {
        "image": torch.from_numpy(prepared.rgb.transpose(2, 0, 1).copy()),
        "mask": torch.from_numpy(prepared.mask[None].copy()),
        "material_uv": torch.from_numpy(uv.transpose(2, 0, 1).astype(np.float32)),
        "label_support": torch.from_numpy(support[None]),
        "raw_photo": torch.from_numpy(raw.transpose(2, 0, 1).astype(np.float32)),
        "photo_hw": torch.tensor(rgb.shape[:2]),
        "unit_to_photo": torch.from_numpy(prepared.unit_to_photo.astype(np.float32)),
        "canonical_xy": canonical_xy,
        "canonical_xyz": canonical_xyz,
    }


class ForegroundPages(Dataset):
    def __init__(
        self,
        manifest,
        split,
        *,
        input_size=256,
        seed=131,
        boundary_checkpoint=None,
        boundary_device="cpu",
        isotropic_augmentation=False,
        source_warp="none",
    ):
        if split not in {"train", "validation"}:
            raise ValueError(
                "Foreground development data supports train/validation only"
            )

        if split == "validation" and boundary_checkpoint is None:
            raise ValueError(
                "Validation foreground must come from an RGB boundary model"
            )

        if boundary_device not in {"cpu", "cuda"}:
            raise ValueError("Foreground boundary prediction needs CPU or CUDA")

        if type(isotropic_augmentation) is not bool:
            raise ValueError("Isotropic foreground augmentation must be a boolean")

        self.manifest = Path(manifest)
        self.isotropic_augmentation = isotropic_augmentation
        self.pages = RGBPages(manifest, split, seed=seed, source_warp=source_warp)
        self.split = split
        self.input_size = input_size
        self.boundary = None

        if boundary_checkpoint is not None:
            self.boundary, _ = load_boundary_checkpoint(boundary_checkpoint)
            self.boundary.to(boundary_device).eval().requires_grad_(False)

        self.fixed = None

        if split == "validation":
            self.fixed = [self.item(index) for index in range(len(self.pages))]

    def __len__(self):
        return len(self.pages)

    def item(self, index):
        arguments = {"return_geometry": True}

        if self.isotropic_augmentation:
            arguments["isotropic_augmentation"] = True

        rgb, mask, xy, geometry = self.pages.composition(index, **arguments)
        entry = self.pages.entries[index]

        try:
            boundary = (
                {"mask": mask.astype(bool)}
                if self.boundary is None
                else predict_boundary(self.boundary, rgb)
            )
            item = foreground_supervision(
                rgb,
                boundary,
                geometry["material_uv"],
                geometry["support"],
                xy,
                self.pages.samples[index]["xyz"],
                input_size=self.input_size,
            )
        except ValueError as error:
            return {"id": entry["id"], "rejected": True, "reason": str(error)}

        return {
            **item,
            "id": entry["id"],
            "source_dataset": entry["source_dataset"],
            "rejected": False,
        }

    def __getitem__(self, index):
        if self.fixed is not None:
            return self.fixed[index]

        return self.item(index)


def collate_foregrounds(items):
    """Keep rejected capture identities while batching only valid target tensors."""
    from torch.utils.data import default_collate

    accepted = [item for item in items if not item["rejected"]]
    rejected = [item for item in items if item["rejected"]]
    batch = default_collate(accepted) if accepted else None
    return batch, rejected
