"""Compare fitted training pages with held-out pages in one cached image frame."""

from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
import torch

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.map_inference import predict_backward_map
from oneshotscan.geometry.map_training import cell_jacobians


def stratified_indices(entries, limit, *, seed=743):
    """Select a reproducible, balanced sample without inspecting model errors."""
    if type(limit) is not int or limit < 1:
        raise ValueError("The fit audit needs a positive sample limit")

    groups = defaultdict(list)

    for index, entry in enumerate(entries):
        groups[entry["source_dataset"]].append(index)

    rng = np.random.default_rng(seed)
    queues = {
        source: list(rng.permutation(indices))
        for source, indices in sorted(groups.items())
    }
    selected = []

    while len(selected) < min(limit, len(entries)):
        for indices in queues.values():
            if indices and len(selected) < limit:
                selected.append(int(indices.pop()))

    return selected


def fixed_composition(pages, index):
    """Freeze training augmentation without changing its texture-family split."""
    original_rng = pages.rng
    pages.rng = np.random.default_rng(10000 + index)

    try:
        return pages.composition(index, isotropic_augmentation=True)
    finally:
        pages.rng = original_rng


def map_errors(prediction, reference_xy, image_hw):
    """Score the raw map, preserving every point and counting topology failures."""
    grid = np.asarray(prediction, dtype=np.float64)

    if (
        grid.ndim != 3
        or grid.shape[-1] != 2
        or min(grid.shape[:2]) < 3
        or not np.isfinite(grid).all()
    ):
        raise ValueError("The raw map must contain finite source coordinates")

    corners = cell_jacobians(torch.from_numpy(grid.transpose(2, 0, 1).copy())[None])

    if not (corners > 0).all():
        raise ValueError("The raw learned coordinate map folds or overlaps")

    reference_xy = np.asarray(reference_xy)
    page_corners = reference_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(page_corners.sum(axis=-1)))
    canonical = np.rot90(reference_xy, origin).copy()
    material = unit_lattice(grid.shape[:2]).reshape(-1, 2)
    expected = sample_grid(canonical, material).reshape(grid.shape)
    delta = grid - expected
    normalized = delta * (320 / np.asarray(image_hw[::-1]))
    return {
        "source_px": np.linalg.norm(delta, axis=-1).ravel(),
        "320eq_px": np.linalg.norm(normalized, axis=-1).ravel(),
    }


def summarize_records(records, errors):
    summaries = {}

    for source in sorted({record["source_dataset"] for record in records}):
        indices = [
            index
            for index, record in enumerate(records)
            if record["source_dataset"] == source
        ]
        summaries[source] = {
            "captures": len(indices),
            "rejected": sum(records[index]["status"] != "ok" for index in indices),
            **{
                frame: distribution(
                    np.concatenate([errors[index][frame] for index in indices])
                )
                for frame in ("source_px", "320eq_px")
            },
        }

    return summaries


def audit_fit_gap(manifest, boundary, checkpoint, output, *, training_limit=128):
    """Diagnostic only: cached-frame fit cannot qualify native scan accuracy."""
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("The fit audit requires a fresh output directory")

    if type(training_limit) is not int or training_limit < 1:
        raise ValueError("The fit audit needs a positive training limit")

    model, _ = load_dense_checkpoint(checkpoint)
    boundary_model, _ = load_boundary_checkpoint(boundary)
    model.eval()
    boundary_model.eval()
    output.mkdir(parents=True)
    report = {
        "schema": "oneshotscan-geometry-fit-gap-v1",
        "protocol": {
            "training_limit": training_limit,
            "training_selection": "balanced by source, seed 743, independent of errors",
            "augmentation": "fixed per index, isotropic; original texture-family split",
            "frame": "prepared RGB cache pixels; separate from native qualification",
            "annotation_role": "post-inference coordinate scoring only",
            "ground_truth_in_model_inputs": False,
            "qualifies_end_to_end_target": False,
            "model_mapping": model.describe_mapping(),
            "sha256": {
                str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for path in (manifest, boundary, checkpoint, __file__)
            },
        },
        "splits": {},
    }

    for split in ("train", "validation"):
        pages = RGBPages(manifest, split)
        indices = (
            stratified_indices(pages.entries, training_limit)
            if split == "train"
            else list(range(len(pages)))
        )
        records = []
        errors = []

        for index in indices:
            image, _, reference_xy = fixed_composition(pages, index)
            entry = pages.entries[index]
            record = {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "input_hw": list(image.shape[:2]),
            }

            try:
                predicted_boundary = predict_boundary(boundary_model, image)
                with torch.inference_mode():
                    prediction = predict_backward_map(model, image, predicted_boundary)

                measured = map_errors(prediction["xy"], reference_xy, image.shape[:2])
                record["status"] = "ok"
            except ValueError as error:
                count = int(np.prod(model.config.grid_hw))
                measured = {
                    "source_px": np.full(count, np.hypot(*image.shape[:2])),
                    "320eq_px": np.full(count, np.hypot(320, 320)),
                }
                record.update(status="rejected", reason=str(error))

            record.update(
                {frame: distribution(values) for frame, values in measured.items()}
            )
            records.append(record)
            errors.append(measured)

        report["splits"][split] = {
            "input_hw": list(pages.input_hw),
            "available": len(pages),
            "evaluated": len(records),
            "by_source": summarize_records(records, errors),
            "per_sample": records,
        }
        write_json(output / "report.json", report)
        del pages

    return report
