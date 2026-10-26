"""Collect experiment evidence and artifact hashes without rewriting metric names."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform


EXPERIMENTS = (
    "smoke-1000",
    "ablation-no-offsets",
    "ablation-no-topology",
    "projected-500",
)


def read_json(path: Path):
    if not path.is_file():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def file_identity(path: Path) -> dict:
    return {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def source_identity(root: Path) -> dict:
    paths = list((root / "src").rglob("*.py"))
    paths.extend((root / "tests").rglob("*.py"))
    paths.extend((root / "shaders").glob("*.frag"))
    paths.extend((root / "scripts").glob("*.py"))
    paths.extend((root / "scripts").glob("*.sh"))
    paths.extend([root / "pyproject.toml", root / ".clang-format"])
    digest = hashlib.sha256()
    identities = {}

    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        identity = file_identity(path)
        identities[relative] = identity["sha256"]
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")

    return {"aggregate_sha256": digest.hexdigest(), "files": identities}


def environment() -> dict:
    packages = {}

    for distribution in (
        "numpy",
        "scipy",
        "Pillow",
        "torch",
        "onnx",
        "onnxruntime",
        "tensorflow-cpu",
        "pytest",
        "black",
        "h5py",
    ):
        try:
            packages[distribution] = version(distribution)
        except PackageNotFoundError:
            packages[distribution] = None

    import cv2

    packages["opencv"] = cv2.__version__
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
    }


def dense_grid_scaling() -> dict:
    from oneshotscan.markers.model import DetectorConfig, TinyGridDetector

    config = DetectorConfig(rows=89, cols=61)
    model = TinyGridDetector(config)
    count = config.spec.count
    output_elements = 3 * count * config.head_size**2 + 5 * count
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return {
        "rows": config.rows,
        "cols": config.cols,
        "parameters": parameters,
        "under_one_million_parameters": parameters < 1_000_000,
        "float32_output_bytes": 4 * output_elements,
        "float32_output_mib": 4 * output_elements / 1024**2,
        "forward_executed": False,
        "scope": "parameter count and output-shape formula only; not peak RAM",
    }


def collect_results(artifacts: Path, root: Path) -> dict:
    experiments = {}

    for name in EXPERIMENTS:
        directory = artifacts / name
        run = read_json(directory / "run.json")

        if run is None:
            experiments[name] = {"status": "not_run"}
            continue

        entry = {
            "status": "run_report_available",
            "training": run["training"],
            "detector": run["detector"],
            "mode": run["mode"],
            "train_samples": run["train_samples"],
            "validation_samples": run["validation_samples"],
            "duration_seconds": run["duration_seconds"],
            "resources": run["resources"],
            "best_step": run["best_step"],
            "best_validation": run["best_validation"],
            "manifest_sha256": run["manifest_sha256"],
            "export": read_json(directory / "export" / "export-report.json"),
            "torch_cpu_benchmark": read_json(directory / "torch-cpu-benchmark.json"),
        }

        for filename, key in (
            ("detection-test.json", "detection_test"),
            ("detection-int8-test.json", "detection_int8_test"),
        ):
            evaluation = read_json(directory / filename)
            entry[key] = evaluation["summary"] if evaluation is not None else None

        artifact_identities = {}

        for relative in (
            "best.pt",
            "calibrated.pt",
            "export/detector.onnx",
            "export/detector.int8.tflite",
        ):
            path = directory / relative

            if path.is_file():
                artifact_identities[relative] = file_identity(path)

        entry["artifact_files"] = artifact_identities
        experiments[name] = entry

    geometry = {}

    for directory_name, filename in (
        ("geometry-oracle", "geometry-report.json"),
        ("geometry-learned", "geometry-report.json"),
        ("projected-geometry", "projected-report.json"),
    ):
        report = read_json(artifacts / directory_name / filename)

        if report is None:
            geometry[directory_name] = {"status": "not_run"}
            continue

        reasons = Counter(
            record["reason"]
            for record in report["per_sample"]
            if record["status"] == "rejected"
        )
        geometry[directory_name] = {
            "summary": report["summary"],
            "track": report.get("track"),
            "rejection_reason_counts_across_records": dict(reasons),
            "report_identity": file_identity(artifacts / directory_name / filename),
        }

    return {
        "schema_version": 1,
        "environment": environment(),
        "source_identity": source_identity(root),
        "experiments": experiments,
        "geometry": geometry,
        "dense_indexed_output_scaling": dense_grid_scaling(),
        "real_data_training": False,
        "android_hardware_measurements": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("docs/smoke-results.json"))
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = collect_results(arguments.artifacts, root)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "source_sha256": report["source_identity"]["aggregate_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
