"""Freeze all RGB-only line-bundle maps first; score consumed regressions later.

Run from the repository root with PYTHONPATH=src:. . There is no learned
inference, parameter sweep, reference-dependent output selection or GPU work.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from research.raw_v3_physical.line_bundle import (
    LineBundleConfig, cell_jacobians, refine_line_bundle, uv_lattice,
)
from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.pipeline.raw_scan import render_raw, sample_grid


SOURCE_FILES = (
    "research/raw_v3_physical/line_bundle.py",
    "scripts/probe_raw_v3_physical.py",
    "docs/raw-v3-physical-protocol.md",
    "src/oneshotscan/geometry/boundary_refinement.py",
    "src/oneshotscan/geometry/resample.py",
    "src/oneshotscan/pipeline/raw_scan.py",
    "src/oneshotscan/evaluation/paired_geometry.py",
)
NATIVE_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
WARP_CATEGORIES = ("curved", "fold", "incomplete", "perspective", "random", "rotate")
METHODS = ("baseline", "refined")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_cases():
    """Fixed inference inputs only; never read archived reports/scoring arrays."""
    cases = []
    for dataset, identifiers in (
        ("uvdoc", [f"{number:05d}" for number in range(50)]),
        ("native", NATIVE_IDS),
        ("warpdoc", [f"{category}-{number:04d}" for category in WARP_CATEGORIES for number in (0, 1)]),
    ):
        for identifier in identifiers:
            if dataset == "uvdoc":
                photo = f"data/raw-scan-benchmark/img/{identifier}.png"
            elif dataset == "native":
                photo = f"docs/examples/content-cyclic-native-v1/{identifier}-input.png"
            else:
                category, number = identifier.rsplit("-", 1)
                photo = f"data/warpdoc-check-v2/image/{category}/{number}.jpg"
            cases.append({
                "dataset": dataset, "id": identifier, "photo": photo,
                "input_map": f"artifacts/raw-production-{dataset}-v2/{identifier}/balanced/backward-map.npz",
            })
    return cases


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"count": 0, "median": None, "p95": None, "maximum": None}
    return {"count": int(values.size), "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)), "maximum": float(np.max(values))}


def freeze(args):
    """All 65 predictions are persisted before even importing a label loader."""
    cases = selected_cases()
    # A missing photograph prevents inference; a missing baseline map is a
    # retained rejected baseline, not permission to drop that capture.
    missing = [case["photo"] for case in cases if not Path(case["photo"]).is_file()]
    if missing:
        raise FileNotFoundError("Missing fixed inference inputs: " + ", ".join(missing))
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "raw-v3-physical-frozen-line-bundle-1",
        "role": "consumed development regression data only; not independent validation",
        "baseline": "frozen v2 balanced maps; no per-image baseline selection",
        "config": asdict(LineBundleConfig()), "selected_cases": cases,
        "source_sha256": {path: sha256(path) for path in SOURCE_FILES},
        "references_during_prediction": False, "all_predictions_before_scoring": True,
    }
    write_json(args.output / "protocol.json", protocol)
    records = []
    for case in cases:
        directory = args.output / "predictions" / case["dataset"] / case["id"]
        directory.mkdir(parents=True)
        photo = read_rgb(case["photo"])
        baseline_available = Path(case["input_map"]).is_file()
        if baseline_available:
            with np.load(case["input_map"], allow_pickle=False) as saved:
                original = saved["xy"].copy()
                output_hw = saved["output_hw"].copy()
                alignment = str(saved["grid_alignment"])
        else:
            original = np.empty((0, 0, 2), dtype=float)
            output_hw = np.asarray(photo.shape[:2])
            alignment = "endpoints"
        started = time.perf_counter()
        tracks = {}
        try:
            if not baseline_available:
                raise ValueError("Frozen v2 baseline map is absent; retain capture with rejection penalties")
            if alignment != "endpoints":
                raise ValueError("This fixed experiment requires endpoint-aligned input grids")
            result = refine_line_bundle(photo, original, output_hw)
            refined, diagnostic = result.xy, result.diagnostics
            for axis, axis_tracks in enumerate(result.tracks):
                for index, track in enumerate(axis_tracks):
                    tracks[f"axis{axis}_track{index:03d}"] = track
                if result.coefficients[axis] is not None:
                    tracks[f"axis{axis}_coefficients"] = result.coefficients[axis]
        except (ValueError, np.linalg.LinAlgError) as error:
            refined = original.copy()
            diagnostic = {"status": "rejected-input-or-solve", "reason": str(error)}
        elapsed = time.perf_counter() - started
        map_path = directory / "maps.npz"
        np.savez_compressed(map_path, baseline=original, refined=refined,
                            output_hw=output_hw, photo_hw=photo.shape[:2])
        tracks_path = directory / "observed-tracks.npz"
        np.savez_compressed(tracks_path, **tracks)
        preview_path = directory / "refined-original-sample.png"
        preview_failure = None
        try:
            preview_hw = np.maximum(32, np.rint(output_hw * 1000 / output_hw.max())).astype(int)
            preview, _ = render_raw(photo, refined, tuple(preview_hw))
            write_rgb(preview_path, preview)
        except ValueError as error:
            preview_failure = str(error)
        record = {
            **case, "photo_sha256": sha256(case["photo"]),
            "input_map_sha256": sha256(case["input_map"]) if baseline_available else None,
            "prediction_file": str(map_path.relative_to(args.output)),
            "prediction_sha256": sha256(map_path),
            "tracks_sha256": sha256(tracks_path),
            "preview_sha256": sha256(preview_path) if preview_path.exists() else None,
            "preview_failure": preview_failure,
            "refinement_seconds": elapsed, "diagnostics": diagnostic,
        }
        records.append(record)
        write_json(args.output / "predictions.json", records)
        print(case["dataset"], case["id"], diagnostic["status"], diagnostic["reason"], flush=True)
    write_json(args.output / "freeze.json", {
        "complete": True, "captures": len(cases),
        "protocol_sha256": sha256(args.output / "protocol.json"),
        "records_sha256": sha256(args.output / "predictions.json"),
        "status_counts": dict(Counter(record["diagnostics"]["status"] for record in records)),
    })


def verify_freeze(output):
    frozen = json.loads((output / "freeze.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    records = json.loads((output / "predictions.json").read_text())
    cases = selected_cases()
    if (not frozen["complete"] or frozen["captures"] != len(cases)
            or frozen["protocol_sha256"] != sha256(output / "protocol.json")
            or frozen["records_sha256"] != sha256(output / "predictions.json")
            or protocol["selected_cases"] != cases
            or [{key: record[key] for key in case} for record, case in zip(records, cases)] != cases
            or len(records) != len(cases)
            or protocol["source_sha256"] != {path: sha256(path) for path in SOURCE_FILES}):
        raise ValueError("Incomplete or inconsistent frozen prediction/source receipt")
    for record in records:
        path = output / record["prediction_file"]
        for expected, artifact in (
            (record["photo_sha256"], Path(record["photo"])),
            (record["input_map_sha256"], Path(record["input_map"])),
            (record["prediction_sha256"], path),
            (record["tracks_sha256"], path.parent / "observed-tracks.npz"),
        ):
            if expected is None:
                if artifact.exists():
                    raise ValueError("A frozen absent baseline map was replaced")
            elif sha256(artifact) != expected:
                raise ValueError("Frozen artifact changed: " + str(artifact))
        if record["preview_sha256"] is not None:
            if sha256(path.parent / "refined-original-sample.png") != record["preview_sha256"]:
                raise ValueError("Frozen source-rendered preview changed")
    return protocol, records


def dense_reference(record):
    # Called only from score(), after verifying all 65 frozen predictions.
    from oneshotscan.data.io import load_mat_array

    identifier = record["id"]
    if record["dataset"] == "uvdoc":
        metadata = json.loads(Path(f"data/raw-scan-benchmark/metadata_sample/{identifier}.json").read_text())
        name = metadata["geom_name"]
        if Path(name).name != name:
            raise ValueError("Reference geometry identity must be a plain filename")
        return load_mat_array(Path("data/raw-scan-benchmark/grid2d") / (name + ".mat"), "grid2d")[::2, ::2]
    compositions = json.loads(Path("docs/data/content-and-cyclic-v1/cyclic-native-report.json").read_text())
    composition = next(row["composition"] for row in compositions["per_sample"] if row["id"] == identifier)
    reference = load_mat_array(Path("data/raw-native-references") / (identifier + ".mat"), "grid2d")
    height, width = composition["source_rgb_hw"]
    for _ in range(composition["quarter_turns_ccw"]):
        reference = np.stack((reference[..., 1], width - 1 - reference[..., 0]), -1)
        height, width = width, height
    transform = np.asarray(composition["affine"])
    return reference @ transform[:, :2].T + transform[:, 2]


def score_dense(record, methods, photo_hw):
    reference = dense_reference(record)
    uv = uv_lattice(reference.shape[:2])
    penalty = float(np.hypot(*photo_hw))
    try:
        if cell_jacobians(methods["baseline"]).min() <= 1e-8:
            raise ValueError("invalid baseline")
        gauge = int(np.argmin([
            np.median(np.linalg.norm(sample_grid(np.rot90(methods["baseline"], turns), uv) - reference, axis=-1))
            for turns in range(4)
        ]))
    except ValueError:
        gauge = 0
    scores, arrays = {}, {}
    for name, grid in methods.items():
        try:
            if cell_jacobians(grid).min() <= 1e-8:
                raise ValueError("invalid output grid")
            coordinates = sample_grid(np.rot90(grid, gauge), uv)
            outside = (~np.isfinite(coordinates).all(-1)
                       | ((coordinates < 0) | (coordinates > np.asarray(photo_hw[::-1]) - 1)).any(-1))
            error = np.linalg.norm(coordinates - reference, axis=-1)
            error[outside] = penalty
        except ValueError:
            error = np.full(reference.shape[:2], penalty)
            outside = np.ones(reference.shape[:2], dtype=bool)
        arrays[name] = error
        scores[name] = {**distribution(error), "unsupported_points": int(outside.sum())}
    return scores, arrays, {"metric_only_shared_C4_turns": gauge,
                            "frame": "native source pixels", "reference_grid_hw": list(reference.shape[:2])}


def score_warpdoc(record, methods):
    from oneshotscan.evaluation.paired_geometry import (
        affine_gauge_errors, common_correspondences, invert_grid,
    )

    category, number = record["id"].rsplit("-", 1)
    photo = read_rgb(record["photo"])
    reference = read_rgb(f"data/warpdoc-check-v2/digital/{category}/{number}.jpg")
    source_xy, reference_xy = common_correspondences(photo, reference)
    scores, arrays = {}, {"source_xy": source_xy, "reference_xy": reference_xy}
    for name, grid in methods.items():
        uv, supported = np.zeros_like(source_xy), np.zeros(len(source_xy), dtype=bool)
        if len(source_xy):
            try:
                if cell_jacobians(grid).min() <= 1e-8:
                    raise ValueError("invalid grid")
                uv, supported = invert_grid(grid, source_xy)
            except ValueError:
                pass
        error, evaluation, calibration = affine_gauge_errors(uv, supported, reference_xy, reference.shape[:2])
        arrays[name] = error
        arrays[name + "_supported"] = supported
        arrays["evaluation_indices"], arrays["calibration_indices"] = evaluation, calibration
        scores[name] = {**distribution(error), "source_match_coverage": float(supported.mean()) if len(supported) else 0,
                        "unsupported_evaluation_points": int((~supported[evaluation]).sum())}
    return scores, arrays, {"frame": "reference diagonal fraction; noisy sparse proxy, not dense truth",
                            "common_matches": len(source_xy), "insufficient_matches": len(source_xy) < 12}


def score(args):
    protocol, records = verify_freeze(args.output)
    report_path = args.output / "report.json"
    if report_path.exists():
        raise FileExistsError("Refusing to overwrite scored results")
    errors_directory = args.output / "errors"
    errors_directory.mkdir()
    scored, pools = [], {}
    for record in records:
        with np.load(args.output / record["prediction_file"], allow_pickle=False) as saved:
            methods = {name: saved[name].copy() for name in METHODS}
            photo_hw = saved["photo_hw"].copy()
        if record["diagnostics"]["status"] == "unchanged":
            if not np.array_equal(methods["baseline"], methods["refined"]):
                raise ValueError("An unchanged prediction did not retain the exact baseline")
        if record["dataset"] == "warpdoc":
            scores, errors, metric = score_warpdoc(record, methods)
        else:
            scores, errors, metric = score_dense(record, methods, photo_hw)
        for name in METHODS:
            pools.setdefault(record["dataset"], {}).setdefault(name, []).extend(errors[name].ravel().tolist())
        baseline_median, refined_median = scores["baseline"]["median"], scores["refined"]["median"]
        change = refined_median - baseline_median if baseline_median is not None else None
        scored.append({**record, "scores": scores, "metric": metric, "median_change": change})
        np.savez_compressed(errors_directory / (record["dataset"] + "-" + record["id"] + ".npz"), **errors)
        print(record["dataset"], record["id"], scores, flush=True)
    summaries = {}
    for dataset, errors in pools.items():
        rows = [row for row in scored if row["dataset"] == dataset]
        changes = np.array([row["median_change"] for row in rows if row["median_change"] is not None])
        summaries[dataset] = {
            "captures": len(rows), "methods": {name: distribution(values) for name, values in errors.items()},
            "capture_median_changes": {"improved": int(np.sum(changes < -1e-8)),
                                       "regressed": int(np.sum(changes > 1e-8)),
                                       "unchanged": int(np.sum(np.abs(changes) <= 1e-8)),
                                       "nonempty_captures": len(changes), **distribution(changes)},
            "status_counts": dict(Counter(row["diagnostics"]["status"] for row in rows)),
            "refinement_seconds": distribution([row["refinement_seconds"] for row in rows]),
        }
    report = {"protocol": protocol, "scope": "consumed development regression evidence only",
              "all_65_predictions_frozen_before_any_reference": True,
              "no_post_score_configuration_change": True,
              "summary": summaries, "per_sample": scored}
    write_json(report_path, report)
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/raw-v3-physical/probe"))
    arguments = parser.parse_args()
    (freeze if arguments.stage == "freeze" else score)(arguments)
