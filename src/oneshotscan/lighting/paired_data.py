"""Validated lighting pairs with independently predicted upstream conditions."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from oneshotscan.data.rgb_data import file_hash, safe_path
from oneshotscan.data.training_state import BatchOrder
from oneshotscan.lighting.illumination import srgb_to_linear
from oneshotscan.lighting.illumination_shadow_data import shadow_regions


SCHEMA = "oneshotscan-predicted-photo-lighting-pairs-v1"
ARRAY_FIELDS = {
    "original_rgb",
    "image",
    "target",
    "scan_valid",
    "supervision_valid",
    "geometry",
    "roi",
    "illumination_linear",
    "blank",
}
RGB_FIELDS = {"original_rgb", "image", "target", "illumination_linear", "blank"}


def load_pair_manifest(path):
    path = Path(path)
    payload = json.loads(path.read_text())
    entries = payload.get("samples", [])
    metadata = payload.get("configuration", {})

    if (
        payload.get("schema") != SCHEMA
        or not payload.get("complete")
        or not entries
        or metadata.get("capture_inputs") != ["unmarked RGB photograph"]
        or metadata.get("training_sources") != ["uvdoc-raw"]
        or metadata.get("ground_truth_in_conditioning_inputs") is not False
    ):
        raise ValueError("Lighting pairs require complete predicted-condition receipts")

    identifiers = set()
    geometry_splits = {}

    for entry in entries:
        identifier = entry.get("id")
        split = entry.get("split")
        geometry = entry.get("geometry_id")

        if (
            not isinstance(identifier, str)
            or Path(identifier).name != identifier
            or identifier in {".", ".."}
            or identifier in identifiers
            or split not in {"train", "validation"}
            or not isinstance(geometry, str)
            or not geometry
            or entry.get("status")
            not in {"ok", "unavailable_reference", "rejected_upstream"}
            or (geometry in geometry_splits and geometry_splits[geometry] != split)
        ):
            raise ValueError("Lighting pairs need unique IDs and disjoint geometries")

        identifiers.add(identifier)
        geometry_splits[geometry] = split

        if entry.get("status") != "ok":
            continue

        source = safe_path(path.parent, entry["path"])

        if file_hash(source) != entry["sha256"]:
            raise ValueError("A prepared lighting pair has changed")

        shape = entry.get("work_hw", [])

        if len(shape) != 2 or sorted(shape) != [224, 320]:
            raise ValueError(
                "Lighting pairs require portrait or landscape work buckets"
            )

    return payload


def validate_pair_arrays(arrays, work_hw):
    work_hw = tuple(work_hw)

    if set(arrays) != ARRAY_FIELDS:
        raise ValueError("Prepared lighting arrays have an incompatible contract")

    expected = {
        "original_rgb": (320, 320, 3),
        "image": (*work_hw, 3),
        "target": (*work_hw, 3),
        "scan_valid": work_hw,
        "supervision_valid": work_hw,
        "geometry": (*work_hw, 8),
        "roi": work_hw,
        "illumination_linear": (*work_hw, 3),
        "blank": (*work_hw, 3),
    }

    for name, value in arrays.items():
        if value.shape != expected[name] or not np.isfinite(value).all():
            raise ValueError("Prepared lighting arrays must be finite and aligned")

        if name in RGB_FIELDS and (value.min() < 0 or value.max() > 1):
            raise ValueError("Lighting RGB fields must stay in [0, 1]")

    scan_valid = arrays["scan_valid"]
    supervised = arrays["supervision_valid"]
    roi = arrays["roi"]

    if scan_valid.dtype != np.bool_ or supervised.dtype != np.bool_:
        raise ValueError("Lighting validity fields must be boolean")

    if np.any(supervised & ~scan_valid) or supervised.sum() < 64:
        raise ValueError("Lighting supervision needs at least 64 valid scan pixels")

    if np.any(roi[~scan_valid] != 0) or np.any(roi[scan_valid] <= 0) or np.any(roi > 1):
        raise ValueError("Conditioning ROI must be zero outside and positive inside")


class PredictedLightingPairs(Dataset):
    """Keep scoring masks out of every correction and raw-photo model input."""

    def __init__(self, manifest, split, *, seed=149, augment=True):
        if split not in {"train", "validation"}:
            raise ValueError("Lighting development accepts train/validation only")

        self.manifest = Path(manifest)
        payload = load_pair_manifest(self.manifest)
        self.configuration = payload["configuration"]
        self.all_entries = [
            entry for entry in payload["samples"] if entry["split"] == split
        ]
        self.entries = [entry for entry in self.all_entries if entry["status"] == "ok"]
        self.rejected = [entry for entry in self.all_entries if entry["status"] != "ok"]
        self.split = split
        self.augment = bool(augment and split == "train")
        self.rng = np.random.default_rng(seed)

        if not self.entries:
            raise ValueError(
                "Lighting training needs accepted predicted-condition pairs"
            )

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        source = safe_path(self.manifest.parent, entry["path"])

        with np.load(source, allow_pickle=False) as loaded:
            arrays = {name: loaded[name].copy() for name in loaded.files}

        validate_pair_arrays(arrays, entry["work_hw"])

        if self.augment:
            gain = self.rng.uniform(0.9, 1.05, 3).astype(np.float32)
            observed = np.clip(arrays["image"] * gain, 0, 1)
            supervised = arrays["supervision_valid"] & (observed.max(axis=-1) < 0.995)

            if supervised.sum() >= 64:
                arrays["original_rgb"] = np.clip(arrays["original_rgb"] * gain, 0, 1)
                arrays["image"] = observed
                arrays["blank"] = np.clip(arrays["blank"] * gain, 0, 1)
                arrays["illumination_linear"] = srgb_to_linear(arrays["blank"])
                arrays["supervision_valid"] = supervised

        regions = shadow_regions(
            arrays["target"], arrays["supervision_valid"], arrays["blank"]
        )
        result = {"id": entry["id"], "capture_id": entry["capture_id"]}

        for name in (
            "original_rgb",
            "image",
            "target",
            "geometry",
            "illumination_linear",
            "blank",
        ):
            value = np.ascontiguousarray(arrays[name].transpose(2, 0, 1))
            result[name] = torch.from_numpy(value).float()

        result.update(
            roi=torch.from_numpy(arrays["roi"].copy())[None].float(),
            scan_valid=torch.from_numpy(arrays["scan_valid"]),
            valid=torch.from_numpy(arrays["supervision_valid"]),
            paper=torch.from_numpy(regions["paper"]),
            boundary=torch.from_numpy(regions["shadow_boundary"]),
        )
        return result


class LightingBatchOrder:
    """Replay shuffled batches without mixing portrait and landscape tensor shapes."""

    def __init__(self, entries, batch_size, seed):
        self.generator = torch.Generator().manual_seed(seed)
        self.shapes = sorted({tuple(entry["work_hw"]) for entry in entries})
        self.indices = [
            [i for i, entry in enumerate(entries) if tuple(entry["work_hw"]) == shape]
            for shape in self.shapes
        ]
        self.orders = [
            BatchOrder(len(indices), batch_size, seed + offset + 1)
            for offset, indices in enumerate(self.indices)
        ]
        self.weights = torch.tensor([len(indices) for indices in self.indices]).float()

        if not self.indices or not self.weights.sum():
            raise ValueError("Lighting batch order requires prepared sample buckets")

    def next_indices(self):
        bucket = int(torch.multinomial(self.weights, 1, generator=self.generator))
        return [self.indices[bucket][i] for i in self.orders[bucket].next_indices()]

    def state_dict(self):
        return {
            "shapes": self.shapes,
            "indices": self.indices,
            "generator": self.generator.get_state(),
            "orders": [order.state_dict() for order in self.orders],
        }

    def load_state_dict(self, state):
        if state["shapes"] != self.shapes or state["indices"] != self.indices:
            raise ValueError("Lighting recovery sample buckets have changed")

        if len(state["orders"]) != len(self.orders):
            raise ValueError("Lighting recovery has incompatible bucket states")

        for order, saved in zip(self.orders, state["orders"], strict=True):
            order.load_state_dict(saved)

        self.generator.set_state(state["generator"])


def validation_batches(dataset, batch_size=4):
    for shape in sorted({tuple(entry["work_hw"]) for entry in dataset.entries}):
        indices = [
            index
            for index, entry in enumerate(dataset.entries)
            if tuple(entry["work_hw"]) == shape
        ]

        for start in range(0, len(indices), batch_size):
            yield indices[start : start + batch_size]
