"""Freeze and evaluate the UVDoc-derived marker system without test-set fitting."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from oneshotscan.markers.benchmark_assets import (
    BENCHMARK_PROFILE,
    FREEZE_SCHEMA,
    FROZEN_INFERENCE,
    benchmark_plan,
    download_benchmark,
    file_sha256,
    verify_benchmark_freeze,
)
from oneshotscan.data.io import read_manifest, write_json
from oneshotscan.markers.qualification import (
    HYBRID_DRIFT_LIMITS,
    RAW_LIMITS,
    RESEARCH_TARGETS,
    upper_limit_gate,
)


PROJECT = Path(__file__).resolve().parents[3]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def research_quality_gate(detection, restoration):
    """Include rejected captures in recall and keep the original 512-pixel frame."""
    maps = restoration["summary"]["graph-dense-bilinear"]
    nodes = detection["summary"]["reference_verified_dense"]
    measured = {
        "accepted_capture_fraction_min": maps["successful"] / maps["captures"],
        "all_reference_map_recall_1px_min": maps["all_reference_recall_1px"],
        "matched_pooled_map_p95_px_max": maps["pooled_map_p95_error_512px"],
        "referenced_assigned_marker_index_error_rate_max": nodes[
            "index_error_rate_among_assigned"
        ],
    }
    checks = {}

    for key, limit in RESEARCH_TARGETS.items():
        value = measured[key]
        present = value is not None and np.isfinite(value)
        checks[key] = bool(
            present and (value >= limit if key.endswith("_min") else value <= limit)
        )

    return {
        "result": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "measured": measured,
        "limits": RESEARCH_TARGETS,
        "map_error_frame": "stored 512x512 sample pixels; native errors separate",
    }


def validate_development_ancestry(metadata, entries, appearance, plan):
    train = {e["geometry_id"] for e in entries if e["split"] == "train"}
    validation = {e["geometry_id"] for e in entries if e["split"] == "validation"}
    test = {
        "uvdoc-raw-" + "-".join(capture.split("_")[:2])
        for capture in plan["lock"]["geometry_ids"]
    }

    if (
        len(train) != 774
        or len(validation) != 126
        or metadata.get("training_sources") != ["uvdoc-raw"]
        or any(e.get("source_dataset") != "uvdoc-raw" for e in entries)
        or train != set(metadata.get("train_geometries", []))
        or validation != set(metadata.get("validation_geometries", []))
        or train & validation
        or (train | validation) & test
    ):
        raise ValueError("Expected disjoint UVDoc-only 774/126/50 geometry ancestry")

    captures = appearance.get("training_captures", [])

    if (
        appearance.get("fit_split") != "train"
        or appearance.get("source_dataset") != "uvdoc-raw"
        or not captures
        or any(
            item.get("split") != "train" or item.get("geometry_id") not in train
            for item in captures
        )
    ):
        raise ValueError("Marker appearance must have training-only UVDoc ancestry")

    return {
        "train_geometries": sorted(train),
        "validation_geometries": sorted(validation),
        "test_geometries": sorted(test),
        "geometry_overlap": 0,
    }


def create_freeze(run_directory, manifest_path, appearance_path, lock, index, output):
    from oneshotscan.markers.model import load_checkpoint
    from oneshotscan.evaluation.text_evaluation import FROZEN_OCR, ocr_engine_receipt

    run = Path(run_directory)
    manifest = Path(manifest_path)
    appearance_path = Path(appearance_path)
    output = Path(output)

    if output.exists():
        raise FileExistsError("A benchmark freeze requires a fresh directory")

    plan = benchmark_plan(lock, index)
    checkpoint = run / "calibrated-3px.pt"
    model, metadata = load_checkpoint(checkpoint)
    entries = read_manifest(manifest)
    appearance = read_json(appearance_path.with_suffix(".json"))
    ancestry = validate_development_ancestry(metadata, entries, appearance, plan)

    if (
        metadata["manifest_sha256"] != file_sha256(manifest)
        or appearance["artifact_sha256"] != file_sha256(appearance_path)
        or model.config.image_size != 512
        or model.config.topology_output != "global"
    ):
        raise ValueError("Selected model, manifest or appearance provenance changed")

    exports = run / "export-occluded-256"
    export_report = read_json(exports / "export-report.json")
    pair = read_json(run / "paired-crop-canvas-validation.json")
    detection = read_json(run / "detection-crop-canvas-validation-int8/metrics.json")
    restoration = read_json(
        run / "restoration-crop-canvas-validation-int8/restoration-report.json"
    )
    robustness = read_json(run / "robustness-crop-canvas-validation.json")
    onnx = read_json(run / "onnx-native-crop-parity.json")
    quality = research_quality_gate(detection, restoration)
    integer_hash = file_sha256(exports / "detector.int8.tflite")
    detector_hash = file_sha256(checkpoint)
    drift = upper_limit_gate(pair["hybrid_system"], HYBRID_DRIFT_LIMITS)

    if (
        quality["result"] != "pass"
        or drift["result"] != "pass"
        or robustness["negative_reference_checks"] != "pass"
        or onnx["captures"] != 126
        or max(onnx["max_absolute_errors"].values()) > 2e-4
        or export_report["checkpoint_sha256"] != detector_hash
        or detection["summary"]["model_checkpoint_sha256"] != detector_hash
        or detection["summary"]["integer_artifact_sha256"] != integer_hash
        or export_report["tflite"]["graph_audit"]["float_tensor_count"] != 0
        or not export_report["tflite"]["graph_audit"]["integer_io"]
        or pair["manifest_sha256"] != detection["summary"]["manifest_sha256"]
        or restoration["prediction_metrics_sha256"]
        != file_sha256(run / "detection-crop-canvas-validation-int8/metrics.json")
    ):
        raise ValueError("Development evidence does not qualify this hybrid system")

    engine = ocr_engine_receipt()
    sources = {
        path.relative_to(PROJECT).as_posix(): file_sha256(path)
        for path in sorted((PROJECT / "src/oneshotscan").glob("*.py"))
    }
    copies = {
        "detector.pt": checkpoint,
        "detector.onnx": exports / "detector.onnx",
        "detector.int8.tflite": exports / "detector.int8.tflite",
        "appearance.npz": appearance_path,
        "appearance.json": appearance_path.with_suffix(".json"),
        "benchmark-lock.json": Path(lock),
        "benchmark-index.json": Path(index),
        "development-manifest.json": manifest,
        "validation-pair.json": run / "paired-crop-canvas-validation.json",
        "validation-detection.json": (
            run / "detection-crop-canvas-validation-int8/metrics.json"
        ),
        "validation-restoration.json": (
            run / "restoration-crop-canvas-validation-int8/restoration-report.json"
        ),
        "validation-robustness.json": run / "robustness-crop-canvas-validation.json",
        "validation-onnx.json": run / "onnx-native-crop-parity.json",
        "export-report.json": exports / "export-report.json",
        "training-run.json": run / "run.json",
    }
    output.mkdir(parents=True)

    for name, source in copies.items():
        shutil.copyfile(source, output / name)

    snapshot = output / "source-snapshot.zip"
    paths = sorted((PROJECT / "src/oneshotscan").glob("*.py"))
    paths += sorted((PROJECT / "tests").glob("*.py"))
    paths += [PROJECT / "pyproject.toml"]

    with zipfile.ZipFile(snapshot, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(PROJECT).as_posix())

    freeze = {
        "schema": FREEZE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_lock_sha256": file_sha256(lock),
        "benchmark_index_sha256": file_sha256(index),
        "benchmark_profile": BENCHMARK_PROFILE,
        "inference": FROZEN_INFERENCE,
        "training_sources": ["uvdoc-raw"],
        "ancestry": ancestry,
        "project_source_sha256": sources,
        "assets": {path.name: file_sha256(path) for path in sorted(output.iterdir())},
        "raw_limits": RAW_LIMITS,
        "hybrid_drift_limits": HYBRID_DRIFT_LIMITS,
        "research_targets": RESEARCH_TARGETS,
        "development_quality": quality,
        "development_hybrid_drift": drift,
        "standalone_raw_detector_gate": pair["raw_detector"]["unchanged_release_gate"],
        "text_evaluation": FROZEN_OCR,
        "ocr_engine": engine,
        "scope": {
            "system": "CNN plus observed marker graph; source-pixel resampling",
            "input": "derived UVDoc marker exposure, registered document RGB",
            "domain": "interior rows 4..84, columns 3..57; not full page",
            "surface_model": "2D material correspondence; not unique 3D recovery",
            "mobile_hardware_validated": False,
            "real_one_shot_spectral_capture_validated": False,
        },
        "test_policy": "One frozen evaluation; no fitting or selection from test",
    }
    write_json(output / "freeze.json", freeze)
    verify_benchmark_freeze(output / "freeze.json", lock, index)
    return freeze


def verify_test_dataset(freeze_path, lock, index, manifest_path):
    freeze = verify_benchmark_freeze(freeze_path, lock, index)
    manifest = Path(manifest_path)
    entries = read_manifest(manifest)
    expected = set(freeze["ancestry"]["test_geometries"])

    if (
        len(entries) != 50
        or {entry["geometry_id"] for entry in entries} != expected
        or any(
            entry["source_dataset"] != "uvdoc-benchmark" or entry["split"] != "test"
            for entry in entries
        )
        or read_json(manifest).get("freeze_sha256") != file_sha256(freeze_path)
    ):
        raise ValueError("Expected all 50 frozen test-only benchmark geometries")

    return freeze


def run_phase(arguments):
    if arguments.phase == "freeze":
        return create_freeze(
            arguments.run,
            arguments.manifest,
            arguments.appearance,
            arguments.lock,
            arguments.index,
            arguments.output,
        )

    if not arguments.allow_test:
        raise ValueError("Benchmark phases require explicit frozen-test opt-in")

    freeze_path = Path(arguments.freeze)
    lock = freeze_path.parent / "benchmark-lock.json"
    index = freeze_path.parent / "benchmark-index.json"

    if arguments.phase == "download":
        return download_benchmark(
            freeze_path,
            lock,
            index,
            arguments.raw,
            budget_bytes=arguments.budget_bytes,
            allow_test=True,
        )

    if arguments.phase == "import":
        from oneshotscan.markers.benchmark import import_benchmark

        return import_benchmark(
            freeze_path,
            lock,
            index,
            arguments.raw,
            arguments.dataset,
            allow_test=True,
        )

    manifest = Path(arguments.dataset) / "manifest.json"
    verify_test_dataset(freeze_path, lock, index, manifest)
    destination = freeze_path.parent
    native = manifest.parent / "native"

    if arguments.phase == "detect":
        from oneshotscan.markers.quality import evaluate_uv_graph

        integer = arguments.runtime == "int8"
        return evaluate_uv_graph(
            destination / "detector.pt",
            manifest,
            native,
            destination / ("heldout-detection-" + arguments.runtime),
            split="test",
            allow_test=True,
            device="cpu" if integer else "cuda",
            tflite_path=(destination / "detector.int8.tflite") if integer else None,
            **FROZEN_INFERENCE,
        )

    if arguments.phase == "restore":
        from oneshotscan.markers.uv_evaluation import evaluate_uv_restoration

        return evaluate_uv_restoration(
            manifest,
            native,
            destination / ("heldout-detection-" + arguments.runtime),
            destination / ("heldout-restoration-" + arguments.runtime),
            split="test",
            allow_test=True,
        )

    if arguments.phase == "pair":
        from oneshotscan.markers.qualification import evaluate_uv_pair

        return evaluate_uv_pair(
            manifest,
            native,
            destination / "heldout-detection-float",
            destination / "heldout-detection-int8",
            destination / "heldout-pair.json",
            split="test",
            allow_test=True,
        )

    if arguments.phase == "text":
        from oneshotscan.evaluation.text_evaluation import evaluate_uv_text

        return evaluate_uv_text(
            freeze_path,
            lock,
            index,
            manifest,
            arguments.raw,
            destination / "heldout-detection-int8",
            destination / "heldout-text",
            allow_test=True,
            resume=arguments.resume,
        )

    detection = read_json(destination / "heldout-detection-int8/metrics.json")
    restoration = read_json(
        destination / "heldout-restoration-int8/restoration-report.json"
    )
    pair = read_json(destination / "heldout-pair.json")
    report = {
        "freeze_sha256": file_sha256(freeze_path),
        "manifest_sha256": file_sha256(manifest),
        "research_quality": research_quality_gate(detection, restoration),
        "raw_detector": pair["raw_detector"]["unchanged_release_gate"],
        "hybrid_drift": pair["hybrid_system"]["independent_system_drift_gate"],
        "scope": "frozen derived-marker research track, not mobile qualification",
    }
    output = destination / "heldout-qualification.json"

    if output.exists():
        raise FileExistsError("Do not overwrite the frozen qualification report")

    write_json(output, report)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "phase",
        choices=(
            "freeze",
            "download",
            "import",
            "detect",
            "restore",
            "pair",
            "text",
            "qualify",
        ),
    )
    result.add_argument("--freeze")
    result.add_argument("--run")
    result.add_argument("--manifest")
    result.add_argument("--appearance")
    result.add_argument("--lock")
    result.add_argument("--index")
    result.add_argument("--output")
    result.add_argument("--raw")
    result.add_argument("--dataset")
    result.add_argument("--runtime", choices=("float", "int8"), default="int8")
    result.add_argument("--budget-bytes", type=int, default=320 * 1024**2)
    result.add_argument("--allow-test", action="store_true")
    result.add_argument("--resume", action="store_true")
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    report = run_phase(arguments)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
