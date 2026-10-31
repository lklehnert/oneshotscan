"""Annotation-only adequacy control for camera-coupled sheet prediction."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.geometry.camera_sheet import fit_camera_annotations


DIAGONAL_PENALTY_SOURCE_PX = 2202.9071700822983


def material_samples(grid, output_hw=(177, 121)):
    grid = np.asarray(grid)
    height, width = grid.shape[:2]
    y, x = np.meshgrid(
        np.linspace(0, height - 1, output_hw[0]),
        np.linspace(0, width - 1, output_hw[1]),
        indexing="ij",
    )
    row = np.minimum(np.floor(y).astype(int), height - 2)
    column = np.minimum(np.floor(x).astype(int), width - 2)
    dy = (y - row)[..., None]
    dx = (x - column)[..., None]
    return (
        (1 - dy) * (1 - dx) * grid[row, column]
        + (1 - dy) * dx * grid[row, column + 1]
        + dy * (1 - dx) * grid[row + 1, column]
        + dy * dx * grid[row + 1, column + 1]
    )


def statistics(values):
    values = np.asarray(values)
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(manifest, native_rgb_root, output, *, maximum_evaluations=100):
    manifest = Path(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pages = RGBPages(manifest, "validation")

    if len(pages) != 126 or len({entry["id"] for entry in pages.entries}) != 126:
        raise ValueError("This control requires all fixed 126 development captures")

    records = []
    pooled_source = []
    pooled_normalized = []
    pooled_nodes = []
    started = time.monotonic()

    for position, entry in enumerate(pages.entries):
        photo, _, xy, _ = native_validation_composition(
            pages, position, native_rgb_root, isotropic_augmentation=True
        )
        xyz = pages.samples[position]["xyz"]
        case_started = time.monotonic()

        try:
            fit = fit_camera_annotations(
                xyz,
                xy,
                photo.shape[:2],
                maximum_evaluations=maximum_evaluations,
            )
            predicted = material_samples(fit["predicted_xy"])
            target = material_samples(xy)
            support = (
                material_samples(fit["supported"][..., None].astype(float))[..., 0]
                >= 1 - 1e-10
            )
            differences = predicted - target
            source_errors = np.linalg.norm(differences, axis=-1)
            normalized_errors = np.linalg.norm(
                differences * 320 / np.asarray(photo.shape[1::-1]), axis=-1
            )
            source_errors[~support] = DIAGONAL_PENALTY_SOURCE_PX
            normalized_errors[~support] = np.hypot(320, 320)
            node_errors = fit["errors"].copy()
            node_errors[~fit["supported"]] = DIAGONAL_PENALTY_SOURCE_PX
            record = {
                "id": entry["id"],
                "status": "annotation_fit",
                "camera": fit["camera"].tolist(),
                "converged": fit["converged"],
                "evaluations": fit["evaluations"],
                "candidate_count": fit["candidate_count"],
                "supported_node_fraction": float(fit["supported"].mean()),
                "supported_lattice_fraction": float(support.mean()),
            }

            if entry["id"] in ("08_00010_1", "08_00018_1", "10_00041_1"):
                np.savez_compressed(
                    output / f'{entry["id"]}-annotation-control.npz',
                    sheet=fit["sheet"],
                    camera=fit["camera"],
                    target_xy=xy,
                    predicted_xy=fit["predicted_xy"],
                    source_error=source_errors,
                    supported=support,
                )

        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            source_errors = np.full((177, 121), DIAGONAL_PENALTY_SOURCE_PX)
            normalized_errors = np.full((177, 121), np.hypot(320, 320))
            node_errors = np.full(xy.shape[:2], DIAGONAL_PENALTY_SOURCE_PX)
            record = {"id": entry["id"], "status": "failed", "reason": str(error)}

        record.update(
            {
                "source_hw": list(photo.shape[:2]),
                "source_px": statistics(source_errors),
                "320eq_px": statistics(normalized_errors),
                "node_source_px": statistics(node_errors),
                "wall_seconds": time.monotonic() - case_started,
            }
        )
        records.append(record)
        pooled_source.append(source_errors.reshape(-1))
        pooled_normalized.append(normalized_errors.reshape(-1))
        pooled_nodes.append(node_errors.reshape(-1))
        print(json.dumps({"id": entry["id"], "status": record["status"]}), flush=True)

    report = {
        "schema": "oneshotscan camera sheet annotation adequacy control v1",
        "diagnostic_only": True,
        "qualifies_scanner_accuracy": False,
        "annotation_role": "3D sheet and 2D points fit the camera for this control",
        "scope": "all fixed 126 repeatedly used native development captures",
        "camera_family": "uncalibrated central 3x4 projection with fixed scale",
        "captures": len(records),
        "failed": sum(record["status"] == "failed" for record in records),
        "metric_grid_hw": [177, 121],
        "maximum_evaluations_per_initialization": maximum_evaluations,
        "manifest_sha256": digest(manifest),
        "source_sha256": {
            "geometry/camera_sheet.py": digest(
                Path(__file__).parents[1] / "geometry/camera_sheet.py"
            ),
            "evaluation/camera_sheet_audit.py": digest(__file__),
        },
        "annotation_fit_error_source_px_all_captures": statistics(
            np.concatenate(pooled_source)
        ),
        "annotation_fit_error_320eq_px_all_captures": statistics(
            np.concatenate(pooled_normalized)
        ),
        "annotation_fit_node_error_source_px_all_captures": statistics(
            np.concatenate(pooled_nodes)
        ),
        "wall_seconds": time.monotonic() - started,
        "per_sample": records,
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", path)
    print("REPORT_SHA256", digest(path))
    print(
        "ANNOTATION_ONLY_SOURCE_ERROR",
        report["annotation_fit_error_source_px_all_captures"],
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maximum-evaluations", type=int, default=100)
    arguments = vars(parser.parse_args())
    audit(**arguments)


if __name__ == "__main__":
    main()
