"""Training-data preparation for RGB-conditioned coordinate experiments."""

import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from oneshotscan.data.rgb_data import load_rgb_manifest, safe_path
from oneshotscan.geometry.denoising_frames import source_to_analysis_grid


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def save_json(path, payload):
    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)


def select_training_eight(payload, seed):
    """Select four distinct training geometries per permitted source."""
    rng = np.random.default_rng(seed)
    selected = []
    validation = {
        entry["geometry_id"]
        for entry in payload["samples"]
        if entry["split"] == "validation"
    }

    for source in ("doc3d", "uvdoc-raw"):
        candidates = sorted(
            (
                entry
                for entry in payload["samples"]
                if entry["split"] == "train" and entry["source_dataset"] == source
            ),
            key=lambda entry: entry["id"],
        )
        geometries = set()

        for index in rng.permutation(len(candidates)):
            entry = candidates[int(index)]

            if entry["geometry_id"] in geometries:
                continue

            if entry["geometry_id"] in validation:
                raise ValueError("A training geometry occurs in validation")

            geometries.add(entry["geometry_id"])
            selected.append(entry)

            if len(geometries) == 4:
                break

        if len(geometries) != 4:
            raise ValueError("Four distinct training geometries per source are required")

    return selected


def prepare_eight(manifest, output, *, seed=4811):
    manifest, output = Path(manifest), Path(output)
    payload = load_rgb_manifest(manifest)
    selected = select_training_eight(payload, seed)
    output.mkdir(exist_ok=False)
    (output / "samples").mkdir()
    records = []

    for entry in selected:
        source = safe_path(manifest.parent, entry["path"])

        if sha256(source) != entry["sha256"]:
            raise ValueError("A selected training sample differs from its hash")

        relative = f"samples/{entry['id']}.npz"
        destination = output / relative
        shutil.copyfile(source, destination)

        if sha256(destination) != entry["sha256"]:
            raise ValueError("A copied training sample failed verification")

        records.append({**entry, "path": relative})

    subset = {
        **payload,
        "samples": records,
        "textures": [
            entry for entry in payload["textures"] if entry["split"] == "train"
        ],
        "parent_manifest_sha256": sha256(manifest),
        "subset_role": "training-only fixed-eight learnability control",
        "subset_seed": seed,
    }
    save_json(output / "manifest.json", subset)
    load_rgb_manifest(output / "manifest.json")
    return {
        "manifest": str(output / "manifest.json"),
        "ids": [entry["id"] for entry in records],
    }


def material_aspect(xyz):
    points = np.asarray(xyz, dtype=np.float64)

    if (
        points.ndim != 3
        or points.shape[-1] != 3
        or min(points.shape[:2]) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("A finite material-space 3D grid is required for training")

    across = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1)
    down = np.linalg.norm(np.diff(points, axis=0), axis=-1).sum(axis=0)
    ratio = float(np.median(across) / max(float(np.median(down)), 1e-12))

    if not 0.05 <= ratio <= 20:
        raise ValueError("The training page proportion is outside the supported range")

    return ratio


def make_batch(pages, indices, config, device, *, fixed=False, seed=4811):
    images, coordinates, masks, aspects = [], [], [], []
    edge = config.image_edge

    for index in map(int, indices):
        if fixed:
            pages.rng = np.random.default_rng(seed + index)

        image, mask, xy = pages.composition(index, isotropic_augmentation=True)

        if xy.shape != (*config.grid_hw, 2):
            raise ValueError("The annotation and model material grids must agree")

        normalized = source_to_analysis_grid(xy, pages.input_hw, edge)
        images.append(cv2.resize(image, (edge, edge), interpolation=cv2.INTER_AREA))
        coordinates.append(normalized.astype(np.float32))
        masks.append(
            cv2.resize(mask, (edge // 8, edge // 8), interpolation=cv2.INTER_AREA)
        )
        aspects.append(math.log(material_aspect(pages.samples[index]["xyz"])))

    image_tensor = torch.from_numpy(
        np.stack(images).transpose(0, 3, 1, 2).copy()
    ).to(device)
    grid_tensor = torch.from_numpy(
        np.stack(coordinates).transpose(0, 3, 1, 2).copy()
    ).to(device)
    return {
        "image": image_tensor,
        "grid": grid_tensor,
        "mask": torch.from_numpy(np.stack(masks)[:, None].copy()).to(device),
        "log_aspect": torch.tensor(aspects, dtype=torch.float32, device=device),
        "prepared_pixel_scale": (edge - 1) * pages.input_hw[0] / (2 * edge),
    }
