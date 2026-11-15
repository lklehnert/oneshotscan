"""Two-phase CPU probe: freeze every RGB-only prediction, then score labels.

The 50 UVDoc captures are previously used development evidence. No parameters
are fitted here. The ``freeze`` command never reads metadata or annotations;
``score`` verifies the complete frozen receipt before opening any labels.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.boundary_refinement import (
    BoundaryRefinementConfig, cell_jacobians, refine_boundary_grid,
)
from oneshotscan.geometry.resample import bilinear_samples


SOURCE_FILES = (
    Path("src/oneshotscan/geometry/boundary_refinement.py"),
    Path("src/oneshotscan/geometry/resample.py"),
    Path("scripts/probe_boundary_refinement.py"),
)
IDENTIFIERS = tuple(f"{number:05d}" for number in range(50))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(np.max(values)),
    }


def sample_grid(grid, uv):
    """Endpoint-aligned coordinate sampling, independent of changing backends."""
    return bilinear_samples(grid, uv * (np.asarray(grid.shape[1::-1]) - 1))[0]


def freeze(args):
    """Use raw ``xy`` only: archived ``aligned`` arrays use scoring labels."""
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = args.output / "predictions"
    predictions.mkdir()
    protocol = {
        "schema": "oneshotscan-boundary-refinement-frozen-v2",
        "role": "fixed-configuration exploratory development ablation, not unseen test",
        "device": "CPU; no learned inference or optimization",
        "config": asdict(BoundaryRefinementConfig()),
        "selected_ids": list(IDENTIFIERS),
        "ground_truth_in_inference": False,
        "archived_aligned_grids_used": False,
        "source_sha256": {str(path): sha256(path) for path in SOURCE_FILES},
        "all_predictions_frozen_before_any_label_access": True,
        "geometry_only": True,
    }
    write_json(args.output / "protocol.json", protocol)
    records = []
    for identifier in IDENTIFIERS:
        photo_path = args.data / "img" / (identifier + ".png")
        grid_path = args.grids / (identifier + "-grid.npz")
        photo = read_rgb(photo_path)
        with np.load(grid_path, allow_pickle=False) as archive:
            original = archive["xy"].copy()
        started = time.perf_counter()
        try:
            result = refine_boundary_grid(photo, original)
            corrected = result.xy
            diagnostic = result.diagnostics
            constraints, targets = result.constraint_indices, result.constraint_targets_xy
        except ValueError as error:
            corrected = original.copy()
            diagnostic = {"status": "invalid-input", "reason": str(error)}
            constraints, targets = np.empty((0, 2), dtype=int), np.empty((0, 2))
        path = predictions / (identifier + ".npz")
        np.savez_compressed(
            path, baseline=original, refined=corrected,
            constraint_indices=constraints, constraint_targets_xy=targets,
            photo_hw=np.asarray(photo.shape[:2]),
        )
        record = {
            "id": identifier,
            "photo_sha256": sha256(photo_path),
            "input_grid_sha256": sha256(grid_path),
            "prediction_sha256": sha256(path),
            "seconds": time.perf_counter() - started,
            "diagnostics": diagnostic,
        }
        records.append(record)
        write_json(args.output / "predictions.json", records)
        print(identifier, diagnostic["status"], diagnostic.get("constraint_count", 0), flush=True)
    write_json(args.output / "freeze.json", {
        "protocol_sha256": sha256(args.output / "protocol.json"),
        "records_sha256": sha256(args.output / "predictions.json"),
        "captures": len(records),
        "complete": True,
        "status_counts": dict(Counter(r["diagnostics"]["status"] for r in records)),
    })


def verify_freeze(args):
    frozen = json.loads((args.output / "freeze.json").read_text())
    protocol = json.loads((args.output / "protocol.json").read_text())
    records = json.loads((args.output / "predictions.json").read_text())
    if (
        not frozen["complete"] or frozen["captures"] != 50
        or frozen["protocol_sha256"] != sha256(args.output / "protocol.json")
        or frozen["records_sha256"] != sha256(args.output / "predictions.json")
        or [record["id"] for record in records] != list(IDENTIFIERS)
        or protocol["source_sha256"] != {str(path): sha256(path) for path in SOURCE_FILES}
    ):
        raise ValueError("Complete frozen prediction/source receipt is inconsistent")
    for record in records:
        identifier = record["id"]
        if record["prediction_sha256"] != sha256(args.output / "predictions" / (identifier + ".npz")):
            raise ValueError("A frozen prediction has changed")
        if record["photo_sha256"] != sha256(args.data / "img" / (identifier + ".png")):
            raise ValueError("A frozen source photo has changed")
    return protocol, records


def score(args):
    protocol, records = verify_freeze(args)
    if (args.output / "report.json").exists():
        raise FileExistsError("Scored results must not be overwritten")
    # This import and all label access occur only after the complete receipt
    # has been verified. Neither reference arrays nor metric gauges go back
    # into the refinement or change its fixed configuration.
    from oneshotscan.data.io import load_mat_array

    errors_directory = args.output / "errors"
    errors_directory.mkdir()
    pooled = {"baseline": [], "refined": []}
    changes = []
    scored = []
    for record in records:
        identifier = record["id"]
        metadata = json.loads((args.data / "metadata_sample" / (identifier + ".json")).read_text())
        geometry_name = metadata["geom_name"]
        if Path(geometry_name).name != geometry_name:
            raise ValueError("Geometry identity must be a plain filename")
        reference = np.asarray(load_mat_array(
            args.data / "grid2d" / (geometry_name + ".mat"), "grid2d"
        ), dtype=float)[::2, ::2]
        if reference.shape != (45, 31, 2):
            raise ValueError("Scoring requires the zero-based 45x31 reference")
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 45))
        uv = np.stack((u, v), axis=-1)
        with np.load(args.output / "predictions" / (identifier + ".npz"), allow_pickle=False) as arrays:
            methods = {key: arrays[key].copy() for key in pooled}
            photo_hw = arrays["photo_hw"].copy()
        # Use one baseline-derived material-chart gauge for both arms. This
        # is a scoring convenience, not an inferred reading orientation.
        try:
            if cell_jacobians(methods["baseline"]).min() <= 1e-8:
                raise ValueError("invalid baseline")
            gauge = int(np.argmin([
                np.median(np.linalg.norm(sample_grid(np.rot90(methods["baseline"], k), uv) - reference, axis=-1))
                for k in range(4)
            ]))
        except ValueError:
            gauge = 0  # The invalid grid receives full penalties below.
        penalty = float(np.hypot(*photo_hw))
        sample_errors, measured = {}, {}
        for name, grid in methods.items():
            try:
                if cell_jacobians(grid).min() <= 1e-8:
                    raise ValueError("nonpositive Jacobian")
                aligned = sample_grid(np.rot90(grid, gauge), uv)
                error = np.linalg.norm(aligned - reference, axis=-1)
                unsupported = ~np.isfinite(aligned).all(axis=-1) | (
                    (aligned < 0) | (aligned > np.asarray(photo_hw[::-1]) - 1)
                ).any(axis=-1)
                error[unsupported] = penalty
            except ValueError:
                error = np.full(reference.shape[:2], penalty)
                unsupported = np.ones(reference.shape[:2], dtype=bool)
            sample_errors[name] = error
            pooled[name].extend(error.ravel().tolist())
            measured[name] = {**distribution(error), "unsupported_points": int(unsupported.sum())}
        delta = measured["refined"]["median"] - measured["baseline"]["median"]
        changes.append(delta)
        scored.append({**record, "scores": measured, "median_change_source_px": delta,
                       "metric_only_quarter_turns": gauge, "reference_geometry": geometry_name})
        np.savez_compressed(errors_directory / (identifier + ".npz"), **sample_errors)
        print(identifier, json.dumps(measured), flush=True)
    report = {
        "protocol": protocol,
        "scoring": {
            "captures": 50, "reference_grid_hw": [45, 31],
            "frame": "native source-photo pixels",
            "failures_and_unsupported_points": "input-photo diagonal; no case exclusions",
            "material_gauge": "shared C4 gauge selected from baseline in scorer only",
            "previously_used_development_data": True,
        },
        "summary": {name: distribution(values) for name, values in pooled.items()},
        "capture_median_changes": {
            "improved": int(np.sum(np.asarray(changes) < -1e-6)),
            "regressed": int(np.sum(np.asarray(changes) > 1e-6)),
            "unchanged": int(np.sum(np.abs(changes) <= 1e-6)),
            **distribution(changes),
        },
        "status_counts": dict(Counter(r["diagnostics"]["status"] for r in records)),
        "cpu_seconds": distribution([r["seconds"] for r in records]),
        "per_sample": scored,
    }
    write_json(args.output / "report.json", report)
    print(json.dumps({key: report[key] for key in ("summary", "capture_median_changes", "status_counts")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--data", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument("--grids", type=Path, default=Path("docs/data/raw-scanner-v1/fullframe"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/boundary-refinement-v2/probe"))
    arguments = parser.parse_args()
    (freeze if arguments.stage == "freeze" else score)(arguments)
