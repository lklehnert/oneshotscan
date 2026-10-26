"""Separate RGB boundary, corner and grid errors on development compositions."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.geometry.compact_grid import (
    GRID_HW,
    load_compact_grid,
    prepare_page,
    transform_points,
)
from oneshotscan.geometry.compact_grid_training import canonical_labels, resize_label
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages


VARIANTS = (
    "predicted",
    "oracle_mask",
    "oracle_corners",
    "oracle_boundary",
)
FAILURE_ERROR_PX = 320.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)) if values.size else None,
        "p95": float(np.quantile(values, 0.95)) if values.size else None,
        "maximum": float(np.max(values)) if values.size else None,
        "recall_3px": float(np.mean(values <= 3)) if values.size else None,
    }


def compare_grid(model, image, boundary, truth, *, device):
    """Oracle variants are privileged diagnostics, never scanner inputs."""
    prepared, homography = prepare_page(
        image, boundary, input_size=model.config.input_size
    )
    tensor = torch.from_numpy(prepared.transpose(2, 0, 1).copy())[None].to(device)

    with torch.inference_mode():
        xy, _ = model(tensor)

    nominal = xy[0].cpu().numpy().transpose(1, 2, 0)
    mapped = transform_points(nominal, homography)
    baseline = transform_points(
        model.nominal[0].cpu().numpy().transpose(1, 2, 0), homography
    )
    expected = resize_label(truth).numpy().transpose(1, 2, 0)
    target_unit = transform_points(expected, np.linalg.inv(homography))
    unit = model.nominal[0].cpu().numpy().transpose(1, 2, 0)
    required = np.abs(target_unit - unit)
    saturated = (np.abs(nominal - unit) >= 0.345).any(axis=-1)
    learned_error = np.linalg.norm(mapped - expected, axis=-1)
    baseline_error = np.linalg.norm(baseline - expected, axis=-1)
    return (
        {
            "status": "ok",
            "learned": distribution(learned_error),
            "corner_homography": distribution(baseline_error),
            "target_outside_residual_range_fraction": float(
                (required >= 0.35).any(axis=-1).mean()
            ),
            "maximum_required_unit_residual": float(required.max()),
            "prediction_near_residual_limit_fraction": float(saturated.mean()),
        },
        learned_error,
        baseline_error,
    )


def selected_indices(pages, count):
    if pages.split == "validation":
        return list(range(len(pages)))

    return np.linspace(0, len(pages) - 1, min(count, len(pages)), dtype=int).tolist()


def diagnose(
    manifest,
    grid_checkpoint,
    boundary_checkpoint,
    output,
    *,
    device="cpu",
    train_count=64,
):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Grid diagnosis needs a fresh output directory")

    if train_count < 1 or device not in {"cpu", "cuda"}:
        raise ValueError("Select a positive training sample count and CPU or CUDA")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA diagnosis requested but unavailable")

    grid, grid_metadata = load_compact_grid(grid_checkpoint)
    boundary_model, _ = load_boundary_checkpoint(boundary_checkpoint)
    grid.to(device).eval()
    boundary_model.to(device).eval()
    hashes = {"grid": sha256(grid_checkpoint), "boundary": sha256(boundary_checkpoint)}
    output.mkdir(parents=True)
    protocol = {
        "schema": "oneshotscan-rgb-grid-diagnosis-v1",
        "role": "development-only error attribution; oracle variants are privileged diagnostics",
        "model_sha256": hashes,
        "manifest_sha256": sha256(manifest),
        "grid_config": grid.config.to_dict(),
        "grid_training_manifest_sha256": grid_metadata["manifest_sha256"],
        "variants": list(VARIANTS),
        "oracle_scope": "annotation mask/corners replace boundary outputs only in named oracle variants",
        "production_changes": False,
        "training_compositions": "uniform geometry subset; one fixed draw per selected geometry, seed 191",
        "validation_compositions": "unchanged deterministic RGBPages validation draws",
        "metric_frame": "320-square composed input pixels",
        "boundary_failure_error_px": FAILURE_ERROR_PX,
        "source_sha256": {
            str(path): sha256(path)
            for path in (
                Path(__file__),
                Path("src/oneshotscan/geometry/compact_grid.py"),
                Path("src/oneshotscan/geometry/compact_grid_training.py"),
                Path("src/oneshotscan/boundary/model.py"),
                Path("src/oneshotscan/data/rgb_data.py"),
            )
        },
    }
    write_json(output / "protocol.json", protocol)
    records = []
    aggregate = {}

    for split in ("train", "validation"):
        pages = RGBPages(manifest, split, seed=191)
        errors = {variant: [] for variant in VARIANTS}
        baselines = {variant: [] for variant in VARIANTS}

        for index in selected_indices(pages, train_count):
            image, mask, xy = pages.composition(index)
            truth, _ = canonical_labels(xy, pages.samples[index]["xyz"])
            true_corners = truth[[0, 0, -1, -1], [0, -1, -1, 0]]
            true_boundary = {"mask": mask >= 0.5, "corners_xy": true_corners}
            record = {
                "id": pages.entries[index]["id"],
                "split": split,
                "source_dataset": pages.entries[index]["source_dataset"],
                "variants": {},
            }
            predicted = None

            try:
                predicted = predict_boundary(boundary_model, image)
                intersection = int((predicted["mask"] & true_boundary["mask"]).sum())
                record["boundary"] = {
                    "corner_errors_px": np.linalg.norm(
                        predicted["corners_xy"] - true_corners, axis=-1
                    ).tolist(),
                    "mask_recall": intersection
                    / max(1, int(true_boundary["mask"].sum())),
                    "mask_precision": intersection
                    / max(1, int(predicted["mask"].sum())),
                }
            except ValueError as error:
                record["boundary"] = {"rejected": True, "reason": str(error)}

            for variant in VARIANTS:
                if predicted is None and variant != "oracle_boundary":
                    item = {"status": "rejected", "reason": "RGB boundary unavailable"}
                    learned = baseline = np.full(GRID_HW, FAILURE_ERROR_PX)
                else:
                    boundary = (
                        true_boundary
                        if variant == "oracle_boundary"
                        else dict(predicted)
                    )

                    if variant == "oracle_mask":
                        boundary["mask"] = true_boundary["mask"]
                    elif variant == "oracle_corners":
                        boundary["corners_xy"] = true_corners

                    try:
                        item, learned, baseline = compare_grid(
                            grid, image, boundary, truth, device=device
                        )
                    except ValueError as error:
                        item = {"status": "rejected", "reason": str(error)}
                        learned = baseline = np.full(GRID_HW, FAILURE_ERROR_PX)

                record["variants"][variant] = item
                errors[variant].extend(learned.ravel())
                baselines[variant].extend(baseline.ravel())

            records.append(record)
            write_json(output / "records.json", records)
            print(
                json.dumps(
                    {"split": split, "id": record["id"], "variants": record["variants"]}
                ),
                flush=True,
            )

        selected = [record for record in records if record["split"] == split]
        aggregate[split] = {
            variant: {
                "captures": len(selected),
                "rejected": sum(
                    record["variants"][variant]["status"] != "ok" for record in selected
                ),
                "learned": distribution(errors[variant]),
                "corner_homography": distribution(baselines[variant]),
            }
            for variant in VARIANTS
        }

    if hashes != {
        "grid": sha256(grid_checkpoint),
        "boundary": sha256(boundary_checkpoint),
    }:
        raise AssertionError("A model changed during grid diagnosis")

    report = {"protocol": protocol, "summary": aggregate, "per_sample": records}
    write_json(output / "report.json", report)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--grid-checkpoint", type=Path, required=True)
    parser.add_argument("--boundary-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--train-count", type=int, default=64)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    print(json.dumps(diagnose(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
