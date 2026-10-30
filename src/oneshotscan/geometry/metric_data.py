"""Training-only inverse-material metric targets and bounded prepared-data access."""

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.io import read_rgb
from oneshotscan.data.rgb_data import (
    INPUT_HW,
    RGBPages,
    file_hash,
    load_rgb_manifest,
    safe_path,
    validate_composition_frame,
)
from oneshotscan.geometry.metric_rectangle import log_metric_from_tensor


class _VerifiedSamples:
    def __init__(self, root, entries, input_hw, capacity):
        self.root = root
        self.entries = entries
        self.input_hw = input_hw
        self.capacity = capacity
        self.cached = OrderedDict()
        self.verified = set()

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        if index in self.cached:
            self.cached.move_to_end(index)
            return self.cached[index]

        entry = self.entries[index]
        path = safe_path(self.root, entry["path"])

        if file_hash(path) != entry["sha256"]:
            raise ValueError("Prepared geometry checksum differs from its manifest")

        with np.load(path, allow_pickle=False) as arrays:
            sample = {key: arrays[key].copy() for key in arrays.files}

        validate_composition_frame(sample, entry["source_dataset"], self.input_hw)
        self.verified.add(entry["id"])
        self.cached[index] = sample

        while len(self.cached) > self.capacity:
            self.cached.popitem(last=False)

        return sample


class MetricTrainingPages(RGBPages):
    """Use the generic compositor with a checksum-verified, bounded sample cache."""

    def __init__(self, manifest, *, seed=1097, identifiers=None, cache_capacity=96):
        if type(cache_capacity) is not int or not 1 <= cache_capacity <= 256:
            raise ValueError("The metric data cache must contain 1..256 samples")

        self.manifest = Path(manifest)
        payload = load_rgb_manifest(self.manifest)
        self.input_hw = tuple(payload.get("input_hw", INPUT_HW))

        if (
            len(self.input_hw) != 2
            or self.input_hw[0] != self.input_hw[1]
            or any(
                type(size) is not int or not 32 <= size <= 1024
                for size in self.input_hw
            )
        ):
            raise ValueError("Prepared metric training needs a square RGB cache frame")

        train = [entry for entry in payload["samples"] if entry["split"] == "train"]

        if identifiers is not None:
            identifiers = list(identifiers)
            wanted = set(identifiers)

            if len(wanted) != len(identifiers) or not wanted:
                raise ValueError("Selected training IDs must be nonempty and unique")

            train = [entry for entry in train if entry["id"] in wanted]

            if {entry["id"] for entry in train} != wanted:
                raise ValueError("Every selected ID must belong to the training split")

        if not train:
            raise ValueError("Metric training needs at least one training capture")

        self.entries = train
        self.split = "train"
        self.source_warp = "none"
        self.rng = np.random.default_rng(seed)
        self.samples = _VerifiedSamples(
            self.manifest.parent, train, self.input_hw, cache_capacity
        )
        self.textures = [
            entry for entry in payload["textures"] if entry["split"] == "train"
        ]
        self.texture_pixels = []

        for entry in self.textures:
            path = Path(entry["path"])

            if file_hash(path) != entry["sha256"]:
                raise ValueError("Training texture differs from its recorded checksum")

            self.texture_pixels.append(read_rgb(path))

        if any(entry["source_dataset"] != "doc3d" for entry in train):
            if not self.texture_pixels:
                raise ValueError("UVDoc metric training needs training-split textures")

        self.manifest_sha256 = file_hash(self.manifest)


def inverse_material_log_metric(material_uv, support, aspect_ratio):
    """Derive two scale-free coefficients from known training material coordinates.

    Material width is measured relative to height. Geometry annotations enter
    only here as training targets; the eventual scanner receives RGB alone.
    Derivatives require a fully supported neighborhood and nonsingular UV map.
    """
    material_uv = np.asarray(material_uv, dtype=float)
    support = np.asarray(support)

    if (
        material_uv.ndim != 3
        or material_uv.shape[-1] != 2
        or min(material_uv.shape[:2]) < 5
        or support.shape != material_uv.shape[:2]
        or not np.isfinite(material_uv).all()
        or not np.isfinite(support).all()
        or not np.isfinite(aspect_ratio)
        or not 0.05 <= aspect_ratio <= 20
    ):
        raise ValueError(
            "Metric targets require finite supported UV and a positive aspect"
        )

    material = material_uv * [aspect_ratio, 1.0]
    derivative_y, derivative_x = np.gradient(material, axis=(0, 1))
    jacobian = np.stack((derivative_x, derivative_y), axis=-1)
    metric = np.swapaxes(jacobian, -1, -2) @ jacobian
    eigenvalues = np.linalg.eigvalsh(metric)
    valid = cv2.erode(
        (support >= 1 - 1e-6).astype(np.uint8),
        np.ones((5, 5), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    valid &= eigenvalues[..., 0] > 1e-14
    valid &= eigenvalues[..., 1] < np.maximum(eigenvalues[..., 0], 1e-14) * 1e8
    coefficients = np.zeros(material_uv.shape, dtype=np.float32)

    if valid.any():
        coefficients[valid] = log_metric_from_tensor(metric[valid]).astype(np.float32)

    return coefficients, valid


def metric_training_example(pages, index, *, input_size=640, fixed_seed=None):
    if pages.split != "train" or type(input_size) is not int or input_size < 32:
        raise ValueError("Metric examples require training data and a valid input size")

    previous_rng = pages.rng

    if fixed_seed is not None:
        pages.rng = np.random.default_rng(fixed_seed)

    try:
        image, mask, _, geometry = pages.composition(index, return_geometry=True)
    finally:
        pages.rng = previous_rng

    width, height = material_dimensions(pages.samples[index]["xyz"])
    coefficients, supported = inverse_material_log_metric(
        geometry["material_uv"], geometry["support"], float(width / height)
    )
    shape = (input_size, input_size)
    image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
    coefficients = cv2.resize(coefficients, shape, interpolation=cv2.INTER_LINEAR)
    supported = (
        cv2.resize(supported.astype(np.float32), shape, interpolation=cv2.INTER_LINEAR)
        >= 1 - 1e-6
    )
    mask = cv2.resize(mask, shape, interpolation=cv2.INTER_LINEAR)
    target = {
        "image": image.transpose(2, 0, 1).copy(),
        "log_metric": coefficients.transpose(2, 0, 1).copy(),
        "metric_supported": supported[None].astype(np.float32),
        "foreground": mask[None].astype(np.float32),
        "id": pages.entries[index]["id"],
    }
    return target
