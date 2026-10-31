"""Training-only targets and RGB compositions for Fourier geometry."""

from collections import Counter
import gc
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch


FOURIER_COORDINATES = "cyclic image-top-left corner; (source xy + 0.5) / source WH"
TRAINING_SOURCES = {"doc3d", "uvdoc-raw"}


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def interpolate_grid_endpoints(grid, output_hw):
    grid = np.asarray(grid, dtype=np.float64)
    y = np.linspace(0, grid.shape[0] - 1, output_hw[0])
    x = np.linspace(0, grid.shape[1] - 1, output_hw[1])
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, grid.shape[0] - 1)
    x1 = np.minimum(x0 + 1, grid.shape[1] - 1)
    ty = (y - y0)[:, None, None]
    tx = (x - x0)[None, :, None]
    upper = (1 - tx) * grid[y0[:, None], x0[None]]
    upper += tx * grid[y0[:, None], x1[None]]
    lower = (1 - tx) * grid[y1[:, None], x0[None]]
    lower += tx * grid[y1[:, None], x1[None]]
    return (1 - ty) * upper + ty * lower


def canonical_training_target(xy, xyz, source_hw, output_hw=(89, 61)):
    """Match the fixed evaluation gauge using training annotations only."""
    xy = np.asarray(xy, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    source_hw = np.asarray(source_hw, dtype=np.float64)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 2
        or xyz.shape != (*xy.shape[:2], 3)
        or source_hw.shape != (2,)
        or (source_hw <= 0).any()
        or not np.isfinite(source_hw).all()
        or not np.isfinite(xy).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError(
            "Finite complete training geometry and source dimensions are required"
        )

    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    oriented_xy = np.rot90(xy, origin)
    oriented_xyz = np.rot90(xyz, origin)
    row_arcs = np.linalg.norm(np.diff(oriented_xyz, axis=1), axis=-1).sum(axis=1)
    column_arcs = np.linalg.norm(np.diff(oriented_xyz, axis=0), axis=-1).sum(axis=0)
    width = float(np.median(row_arcs))
    height = float(np.median(column_arcs))

    if width <= 0 or height <= 0:
        raise ValueError("Training material dimensions must be positive")

    resized = interpolate_grid_endpoints(oriented_xy, output_hw)
    normalized = (resized + 0.5) / source_hw[::-1]
    grid = np.moveaxis(normalized, -1, 0).astype(np.float32)
    return grid, np.float32(np.log(width / height))


def select_training_captures(entries, seed, *, fixed_eight=False):
    if (
        any(entry["split"] != "train" for entry in entries)
        or {entry["source_dataset"] for entry in entries} != TRAINING_SOURCES
        or len({entry["id"] for entry in entries}) != len(entries)
    ):
        raise ValueError(
            "Only unique Doc3D and UVDoc training captures may be selected"
        )

    if not fixed_eight:
        return list(range(len(entries)))

    rng = np.random.default_rng(seed)
    selected = []

    for source in sorted(TRAINING_SOURCES):
        candidates = [
            index
            for index, entry in enumerate(entries)
            if entry["source_dataset"] == source
        ]

        if len(candidates) < 4:
            raise ValueError("Four distinct training captures per source are required")

        selected.extend(rng.choice(candidates, 4, replace=False).tolist())

    return sorted(selected)


def load_training_pages(manifest, seed, *, fixed_eight=False):
    from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest

    manifest = Path(manifest)
    payload = load_rgb_manifest(manifest)
    training = [entry for entry in payload["samples"] if entry["split"] == "train"]
    selected = select_training_captures(training, seed, fixed_eight=fixed_eight)
    pages = RGBPages(manifest, "train", seed=seed)
    pages.entries = [pages.entries[index] for index in selected]
    pages.samples = [pages.samples[index] for index in selected]
    gc.collect()
    provenance = {
        "manifest_sha256": file_sha256(manifest),
        "coordinate_convention": FOURIER_COORDINATES,
        "training_capture_ids": [entry["id"] for entry in pages.entries],
        "training_source_counts": dict(
            Counter(entry["source_dataset"] for entry in pages.entries)
        ),
        "training_geometry_group_counts": {
            source: len(
                {
                    entry["geometry_id"]
                    for entry in pages.entries
                    if entry["source_dataset"] == source
                }
            )
            for source in sorted(TRAINING_SOURCES)
        },
        "development_capture_count": sum(
            entry["split"] == "validation" for entry in payload["samples"]
        ),
        "split_validation": "shared manifest loader checks capture, geometry and texture-family separation",
        "fixed_eight": fixed_eight,
        "prepared_source_hw": list(pages.input_hw),
    }
    return pages, provenance


def compose_training_batch(pages, indices, input_edge, output_hw):
    images = []
    targets = []
    log_aspects = []

    for index in indices:
        photo, _, xy = pages.composition(int(index), isotropic_augmentation=True)
        grid, log_ratio = canonical_training_target(
            xy, pages.samples[int(index)]["xyz"], pages.input_hw, output_hw
        )
        resized = cv2.resize(
            photo, (input_edge, input_edge), interpolation=cv2.INTER_AREA
        )
        images.append(np.moveaxis(resized, -1, 0))
        targets.append(grid)
        log_aspects.append(log_ratio)

    return (
        torch.from_numpy(np.stack(images).astype(np.float32)),
        torch.from_numpy(np.stack(targets).astype(np.float32)),
        torch.from_numpy(np.asarray(log_aspects, dtype=np.float32)),
    )
