"""Pinned public UVDoc-final subset with train/development leakage checks."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from oneshotscan.data.io import load_mat_array
from oneshotscan.data.remote_zip import UVDOC_TRAINING_URL
from scripts.fetch_raw_v3_training import select_samples


INPUT_HW = (712, 488)


class TrainingCorpus:
    def __init__(self, root):
        self.root = Path(root)
        raw = (self.root / "manifest.json").read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        self.manifest = json.loads(raw)
        manifest = self.manifest
        if (
            manifest.get("schema") != "oneshotscan-uvdoc-final-subset-v3"
            or manifest.get("url") != UVDOC_TRAINING_URL
            or manifest.get("locked_sessions") != ["12", "13"]
        ):
            raise ValueError("Unsupported or unpinned training source")
        selection = (self.root / "selection.json").read_bytes()
        if hashlib.sha256(selection).hexdigest() != manifest["selection_sha256"]:
            raise ValueError("Frozen training selection changed")
        metadata = json.loads((self.root / "sample-metadata.json").read_text())
        expected = select_samples(
            metadata, set(manifest["excluded_benchmark_texture_families"])
        )
        if manifest["samples"] != expected:
            raise ValueError("Training selection violates frozen shape/family policy")
        self.train = [x for x in expected if x["split"] == "train"]
        self.development = [x for x in expected if x["split"] == "development"]
        self._verified = set()

    def verified_path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError("Training path escapes the acquired corpus")
        if relative not in self._verified:
            record = self.manifest["files"][relative]
            data = path.read_bytes()
            if (
                len(data) != record["bytes"]
                or hashlib.sha256(data).hexdigest() != record["sha256"]
            ):
                raise ValueError(f"Acquired data changed: {relative}")
            self._verified.add(relative)
        return path

    def rgb(self, record):
        path = self.verified_path(f"img/{record['id']}.png")
        with Image.open(path) as image:
            image = np.asarray(image.convert("RGB"))
        if image.shape[:2] != INPUT_HW:
            raise ValueError("Published training analysis dimensions changed")
        return torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255

    def target(self, record):
        path = self.verified_path(f"grid2d/{record['geom_name']}.mat")
        native = np.asarray(load_mat_array(path, "grid2d"), dtype=np.float32)
        if native.shape != (89, 61, 2) or not np.isfinite(native).all():
            raise ValueError("Invalid native training geometry")
        target = 2 * native[::2, ::2] / np.array([487, 711], dtype=np.float32) - 1
        return torch.from_numpy(target.transpose(2, 0, 1).copy())


def reflect_batch(images, targets, horizontal, vertical):
    """Reflect source and material chart together, preserving map handedness."""
    images, targets = images.clone(), targets.clone()
    for axis, selection, coordinate in ((-1, horizontal, 0), (-2, vertical, 1)):
        images[selection] = images[selection].flip(axis)
        targets[selection] = targets[selection].flip(axis)
        targets[selection, coordinate] *= -1
    return images, targets


def augment(images, targets):
    batch, device = len(images), images.device
    horizontal, vertical = torch.rand(2, batch, device=device) < 0.5
    images, targets = reflect_batch(images, targets, horizontal, vertical)
    brightness = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=device)
    contrast = 0.85 + 0.3 * torch.rand(batch, 1, 1, 1, device=device)
    saturation = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=device)
    mean = images.mean(dim=(-2, -1), keepdim=True)
    images = (images - mean) * contrast + mean
    grey = images.mean(dim=1, keepdim=True)
    images = grey + saturation * (images - grey)
    return (images * brightness).clamp(0, 1), targets
