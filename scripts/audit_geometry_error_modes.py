"""Separate global pose and local shape errors using annotation-only diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.error_modes import oracle_error_modes
from oneshotscan.evaluation.geometry_regions import mapping_region_masks
from oneshotscan.evaluation.photo_geometry import METRIC_HW, distribution
from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.map_inference import predict_backward_map
from oneshotscan.geometry.map_training import cell_jacobians


@torch.no_grad()
def audit(manifest, checkpoint, boundary, native_rgb_root, output):
    output = Path(output)

    if output.exists():
        raise FileExistsError("Diagnostic output must be fresh")

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126:
        raise ValueError("Diagnostic requires the fixed complete 126-capture protocol")

    model, _ = load_dense_checkpoint(checkpoint)
    boundary_model, _ = load_boundary_checkpoint(boundary)
    model.eval()
    boundary_model.eval()
    pooled = {}
    records = []
    started = time.monotonic()
    count = int(np.prod(METRIC_HW))
    implementation = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in (Path("src"), Path("scripts"))
        for path in sorted(directory.rglob("*.py"))
    }

    for index, entry in enumerate(pages.entries):
        image, _, reference_xy, receipt = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        corners = reference_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
        origin = int(np.argmin(corners.sum(axis=-1)))
        reference = np.rot90(reference_xy, origin).copy()
        record = {"id": entry["id"], "input_hw": list(image.shape[:2])}
        penalty = float(np.hypot(*image.shape[:2]))

        try:
            predicted_boundary = predict_boundary(boundary_model, image)
            grid = predict_backward_map(model, image, predicted_boundary)["xy"]
            jacobians = cell_jacobians(
                torch.from_numpy(grid.transpose(2, 0, 1).copy())[None]
            )

            if not (jacobians > 0).all():
                raise ValueError("Raw learned coordinate grid folds or overlaps")

            errors, matrices = oracle_error_modes(grid, reference)
            record.update(status="ok", oracle_matrices=matrices)
        except ValueError as error:
            errors = {
                mode: np.full(count, penalty)
                for mode in (
                    "raw",
                    "translation",
                    "affine",
                    "projective",
                    "reference_planarity",
                )
            }
            record.update(status="rejected", reason=str(error))

        regions = mapping_region_masks(reference_xy, pages.samples[index]["xyz"])
        regions["all"] = np.ones(count, dtype=bool)
        record["source_px"] = {}

        for mode, values in errors.items():
            record["source_px"][mode] = {}

            for name, selected in regions.items():
                samples = values[selected]
                record["source_px"][mode][name] = distribution(samples)
                pooled.setdefault(mode, {}).setdefault(name, []).extend(
                    samples.tolist()
                )

        record["source_receipt"] = receipt
        records.append(record)

    report = {
        "schema": "oneshotscan-oracle-error-modes-v1",
        "scope": "annotation-assisted diagnosis after ordinary RGB prediction",
        "qualifies_end_to_end_target": False,
        "annotation_used_at_inference": False,
        "oracle_alignment_available_to_scanner": False,
        "metric_frame": "original native source-photo pixels",
        "scoring_grid_hw": list(METRIC_HW),
        "fit_grid_hw": [13, 9],
        "rejection_policy": "source-photo diagonal at every scoring point for every mode",
        "captures": len(records),
        "rejected": sum(record["status"] != "ok" for record in records),
        "source_px": {
            mode: {region: distribution(values) for region, values in regions.items()}
            for mode, regions in pooled.items()
        },
        "input_hashes": {
            name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for name, path in {
                "manifest": manifest,
                "checkpoint": checkpoint,
                "boundary": boundary,
            }.items()
        },
        "implementation_hashes": implementation,
        "duration_seconds": time.monotonic() - started,
        "per_sample": records,
    }
    output.mkdir(parents=True)
    write_json(output / "report.json", report)
    summary = {
        "scope": report["scope"],
        "captures": report["captures"],
        "rejected": report["rejected"],
        "source_px_all_points": {
            mode: regions["all"] for mode, regions in report["source_px"].items()
        },
        "duration_seconds": report["duration_seconds"],
    }
    print(json.dumps(summary, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--boundary", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    audit(**vars(arguments))


if __name__ == "__main__":
    main()
