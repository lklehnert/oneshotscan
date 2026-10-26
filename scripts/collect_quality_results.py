"""Collect measured research results and hashes without rerunning experiments."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import cv2

from oneshotscan.markers.benchmark_assets import file_sha256, verify_benchmark_freeze
from oneshotscan.data.io import write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def collect(root, output):
    root = Path(root)
    output = Path(output)

    if output.exists():
        raise FileExistsError("Use a new result snapshot path")

    freeze = verify_benchmark_freeze(
        root / "freeze.json",
        root / "benchmark-lock.json",
        root / "benchmark-index.json",
    )
    report_paths = {
        "detection_float": root / "heldout-detection-float/metrics.json",
        "detection_int8": root / "heldout-detection-int8/metrics.json",
        "restoration_float": root / "heldout-restoration-float/restoration-report.json",
        "restoration_int8": root / "heldout-restoration-int8/restoration-report.json",
        "pair": root / "heldout-pair.json",
        "qualification": root / "heldout-qualification.json",
        "ocr": root / "heldout-text/text-report.json",
        "desktop_profile": root / "desktop-hybrid-profile.json",
        "cli_pixel_audit": root / "cli-benchmark-00000/source-pixel-audit.json",
        "ocr_cache_path_erratum": root / "ocr-cache-path-erratum.json",
    }
    reports = {name: read(path) for name, path in report_paths.items()}
    results = {}

    for name, report in reports.items():
        if name.startswith(("detection_", "restoration_")) or name == "ocr":
            results[name] = report["summary"]
        else:
            results[name] = {
                key: value for key, value in report.items() if key != "per_sample"
            }

    ablation_names = (
        "uvdoc-baseline-12000",
        "uvdoc-augmented-12000",
        "uvdoc-pyramid-12000",
        "uvdoc-pyramid-wide-12000",
        "uvdoc-native-resolution-512-3000",
        "uvdoc-native-resolution-1200-3000",
        "uvdoc-native-resolution-1200-context-3000",
        "uvdoc-global512-detail1200-3000",
        "uvdoc-hierarchical-pyramid-native-12000",
        "uvdoc-hierarchical-tail-control-6000",
        "uvdoc-hierarchical-tail-anchor-6000",
        "uvdoc-hierarchical-dense-pitch-6000",
        "uvdoc-inverse-index-6000",
    )
    ablations = {}

    for name in ablation_names:
        path = Path("artifacts") / name / "run.json"
        run = read(path)
        fields = (
            "training",
            "duration_seconds",
            "best_step",
            "best_validation",
            "train_samples",
            "validation_samples",
            "resources",
            "device_name",
        )
        ablations[name] = {key: run.get(key) for key in fields}
        ablations[name]["run_sha256"] = file_sha256(path)

    packages = {}

    for name in (
        "numpy",
        "scipy",
        "opencv-python-headless",
        "torch",
        "tensorflow",
        "tensorflow-cpu",
        "onnx",
        "onnxruntime",
        "h5py",
        "pytest",
        "setuptools",
        "wheel",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    snapshot = {
        "schema": "flatscan-quality-evidence-v2",
        "freeze_sha256": file_sha256(root / "freeze.json"),
        "freeze": freeze,
        "evidence": {
            name: {"path": path.as_posix(), "sha256": file_sha256(path)}
            for name, path in report_paths.items()
        },
        "results": results,
        "development_ablations": ablations,
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "evaluation_packages": packages,
            "opencv_module_version": cv2.__version__,
            "training_torch": read(root / "training-run.json")["torch_version"],
            "gpu": read(root / "training-run.json")["device_name"],
        },
        "limits": {
            "training_datasets_used": ["UVDoc"],
            "marker_test_exposure": "rendered from held-out UVDoc geometry",
            "document_pixels": "unchanged benchmark RGB; geometric resampling",
            "full_page_or_unique_3d_claim": False,
            "human_transcript_cer_measured": False,
            "android_tested": False,
            "simultaneous_one_shot_hardware_tested": False,
            "official_external_neural_baselines_run": False,
        },
        "historical_failed_test": {
            "path": "artifacts/uvdoc-research-freeze-v1/heldout-qualification.json",
            "role": "108 earlier test captures; consumed and failed, not reused as unseen",
        },
    }
    write_json(output, snapshot)
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    snapshot = collect(arguments.root, arguments.output)
    print(snapshot["schema"], snapshot["freeze_sha256"])


if __name__ == "__main__":
    main()
