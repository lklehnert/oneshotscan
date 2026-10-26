"""UVDoc-only shadow pairs in linear-light and encoded-image formation domains."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from oneshotscan.data.io import read_rgb
from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from oneshotscan.lighting.illumination_model import load_lighting_manifest


DOMAINS = ("linear", "encoded")


def compose_shadow_pair(blank, texture, valid, domain, *, blend=0.9, exposure=1.0):
    """Return an observed image and known texture; neither enters inference as labels."""
    if (
        domain not in DOMAINS
        or blank.ndim != 3
        or blank.shape[-1] != 3
        or texture.ndim != 3
        or texture.shape[-1] != 3
        or valid.shape != blank.shape[:2]
        or not 0 <= blend <= 1
        or not np.isfinite(exposure)
        or exposure <= 0
    ):
        raise ValueError("Shadow composition needs RGB, HW validity and a known domain")

    texture = np.clip(
        cv2.resize(texture, blank.shape[1::-1], interpolation=cv2.INTER_AREA), 0, 1
    )
    reflectance = np.clip((1 - blend) + blend * texture, 0, 1)
    white_linear = float(srgb_to_linear(np.array([[0.97]], dtype=np.float32))[0, 0])

    if domain == "linear":
        illumination = np.clip(srgb_to_linear(blank) * exposure, 0, 1)
        observed = linear_to_srgb(srgb_to_linear(reflectance) * illumination)
        target = linear_to_srgb(srgb_to_linear(reflectance) * white_linear)
    else:
        illumination = np.clip(blank * exposure, 0, 1)
        observed = reflectance * illumination
        target = reflectance * 0.97

    supported = valid.astype(bool) & (blank.min(axis=-1) > 0.03)
    supported &= blank.max(axis=-1) < 0.995
    observed = np.clip(observed, 0, 1).astype(np.float32)
    target = np.clip(target, 0, 1).astype(np.float32)
    return observed, target, supported


def shadow_regions(target, valid, blank):
    """Reference-defined strata used only by supervised loss and evaluation."""
    gray = blank.mean(axis=-1)
    dy, dx = np.gradient(np.log(np.maximum(gray, 0.01)))
    boundary = np.hypot(dx, dy) > 0.04
    boundary = cv2.dilate(boundary.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    paper = valid & (target.min(axis=-1) > 0.85)
    return {
        "all": valid,
        "paper": paper,
        "ink": valid & (target.mean(axis=-1) < 0.7),
        "colored_ink": valid & (target.max(axis=-1) - target.min(axis=-1) > 0.1),
        "shadow_paper": paper & (gray < 0.55),
        "shadow_boundary": valid & boundary,
    }


def shadow_metrics(image, target, valid, blank):
    difference = np.abs(image - target)
    regions = shadow_regions(target, valid, blank)
    return {
        name: {
            "pixels": int(mask.sum()),
            "mae": float(difference[mask].mean()) if mask.any() else None,
        }
        for name, mask in regions.items()
    }


def summarize_shadow_records(records):
    summary = {}

    for domain in DOMAINS:
        selected = [record for record in records if record["domain"] == domain]
        methods = sorted({name for record in selected for name in record["methods"]})
        summary[domain] = {}

        for method in methods:
            regions = sorted(
                {name for record in selected for name in record["methods"][method]}
            )
            summary[domain][method] = {}

            for region in regions:
                entries = [record["methods"][method][region] for record in selected]
                pixels = sum(entry["pixels"] for entry in entries)
                error = sum(
                    entry["pixels"] * entry["mae"]
                    for entry in entries
                    if entry["mae"] is not None
                )
                summary[domain][method][region] = {
                    "pixels": pixels,
                    "mae": error / pixels if pixels else None,
                }

    return summary


class ShadowPairs(Dataset):
    """The existing disjoint UVDoc geometry/family split, at 640x448."""

    def __init__(self, manifest_path, split, *, seed=79, domain=None):
        if split not in {"train", "validation"} or domain not in (*DOMAINS, None):
            raise ValueError(
                "Shadow experiments use development splits and known domains"
            )

        self.path = Path(manifest_path)
        self.manifest = load_lighting_manifest(self.path)
        self.entries = [
            item for item in self.manifest["samples"] if item["split"] == split
        ]
        self.texture_entries = [
            item for item in self.manifest["textures"] if item["split"] == split
        ]

        if not self.entries or not self.texture_entries:
            raise ValueError("Shadow pairs need nonempty geometry and texture splits")

        self.split, self.domain = split, domain
        self.rng = np.random.default_rng(seed)
        root = self.path.parent
        self.blank = [
            np.asarray(Image.open(root / item["shading_path"]).convert("RGB"))
            for item in self.entries
        ]
        self.valid = [
            np.asarray(Image.open(root / item["valid_path"]).convert("L")) > 0
            for item in self.entries
        ]
        self.textures = [read_rgb(root / item["path"]) for item in self.texture_entries]

    def __len__(self):
        return len(self.entries)

    def pair(self, index, *, domain=None):
        rng = self.rng if self.split == "train" else np.random.default_rng(9000 + index)
        texture_index = (
            int(rng.integers(len(self.textures)))
            if self.split == "train"
            else index % len(self.textures)
        )
        selected = domain or self.domain

        if selected is None:
            selected = DOMAINS[int(rng.integers(len(DOMAINS)))]

        texture = self.textures[texture_index]
        blank = self.blank[index].astype(np.float32) / 255
        blend, exposure = 0.9, 1.0

        if self.split == "train":
            blend = float(rng.uniform(0.75, 1.0))
            exposure = float(rng.uniform(0.6, 1.15))

            if rng.random() < 0.5:
                texture = texture[:, ::-1]

        image, target, valid = compose_shadow_pair(
            blank, texture, self.valid[index], selected, blend=blend, exposure=exposure
        )
        return image, target, valid, blank, selected

    def __getitem__(self, index):
        image, target, valid, blank, domain = self.pair(index)
        regions = shadow_regions(target, valid, blank)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "target": torch.from_numpy(np.ascontiguousarray(target.transpose(2, 0, 1))),
            "valid": torch.from_numpy(valid),
            "paper": torch.from_numpy(regions["paper"]),
            "boundary": torch.from_numpy(regions["shadow_boundary"]),
            "domain": domain,
        }
