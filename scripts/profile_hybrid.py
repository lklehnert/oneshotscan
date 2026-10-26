"""Measure the frozen hybrid pipeline on development images, without fitting."""

import argparse
from functools import partial
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from oneshotscan.markers.benchmark_assets import file_sha256, verify_benchmark_freeze
from oneshotscan.data.io import read_manifest, read_rgb, write_json
from oneshotscan.markers.export import TFLiteRunner
from oneshotscan.markers.framing import predict_marker_image
from oneshotscan.markers.model import load_checkpoint
from oneshotscan.markers.quality import refine_uv_prediction
from oneshotscan.markers.uv_pipeline import restore_uv_material
from oneshotscan.data.uvdoc import interior_lattice


def distribution(values):
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "calls": len(values),
    }


def profile(freeze_path, manifest_path, output, *, captures=5, repeats=3):
    freeze_path = Path(freeze_path)
    root = freeze_path.parent
    output = Path(output)
    manifest = Path(manifest_path)
    verify_benchmark_freeze(
        freeze_path, root / "benchmark-lock.json", root / "benchmark-index.json"
    )

    if output.exists() or min(captures, repeats) < 1:
        raise ValueError("Profiling needs positive counts and a fresh report path")

    entries = [
        entry for entry in read_manifest(manifest) if entry["split"] == "validation"
    ]

    if len(entries) < captures or any(
        e["source_dataset"] != "uvdoc-raw" for e in entries
    ):
        raise ValueError("Use development-only UVDoc validation captures")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model, _ = load_checkpoint(root / "detector.pt")
    runner = TFLiteRunner(root / "detector.int8.tflite", threads=2)
    predictor = partial(runner.predict, config=model.config)
    rows, columns = interior_lattice(model.config.spec)
    images = []

    for entry in entries[:captures]:
        native = manifest.parent / "native/samples"
        marker = read_rgb(native / "uv" / (entry["id"] + ".png"))
        source = read_rgb(native / "rgb" / (entry["id"] + ".png"))
        images.append((entry["id"], marker, source))

    def measure(identifier, marker, source):
        started = time.perf_counter()
        prediction = predict_marker_image(predictor, marker, input_frame="uvdoc-canvas")
        inferred = time.perf_counter()
        graph, _, _ = refine_uv_prediction(
            marker,
            prediction,
            model.config.spec,
            rows,
            columns,
            prediction_hw=marker.shape[:2],
            orientation_verified=True,
            reference_mode="coded",
            constrain_references=True,
            centroid_mode="components",
            direction_mode="macro-tps",
        )
        graphed = time.perf_counter()
        status = "accepted"
        reason = None

        try:
            restore_uv_material(
                source,
                graph,
                rows,
                columns,
                (801, 541),
                marker_hw=marker.shape[:2],
                extent="interior",
                filter_name="bilinear",
            )
        except ValueError as error:
            status = "rejected"
            reason = str(error)

        finished = time.perf_counter()
        return {
            "id": identifier,
            "status": status,
            "reason": reason,
            "inference_with_preprocessing_decode_ms": (inferred - started) * 1000,
            "marker_graph_ms": (graphed - inferred) * 1000,
            "geometry_resampling_ms": (finished - graphed) * 1000,
            "end_to_end_ms": (finished - started) * 1000,
        }

    measure(*images[0])
    records = [measure(*image) for _ in range(repeats) for image in images]
    accepted = [record for record in records if record["status"] == "accepted"]
    fields = (
        "inference_with_preprocessing_decode_ms",
        "marker_graph_ms",
        "geometry_resampling_ms",
        "end_to_end_ms",
    )
    report = {
        "freeze_sha256": file_sha256(freeze_path),
        "profiler_sha256": file_sha256(__file__),
        "manifest_sha256": file_sha256(manifest),
        "runtime": "desktop Linux x86-64, TFLite CPU and Python geometry",
        "threads": {"torch": 2, "tflite": 2, "opencv": 2},
        "scope": "resident input arrays to restored 801x541 RGB; excludes disk/acquisition",
        "captures": captures,
        "repeats_per_capture": repeats,
        "warmup_calls": 1,
        "successful_calls": len(accepted),
        "rejected_calls": len(records) - len(accepted),
        "all_calls": {
            field: distribution([record[field] for record in records])
            for field in fields
        },
        "accepted_calls": (
            {
                field: distribution([record[field] for record in accepted])
                for field in fields
            }
            if accepted
            else None
        ),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
        "memory_scope": "whole Python process including PyTorch/TensorFlow; not model RAM",
        "mobile_hardware": False,
        "records": records,
    }
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    report = profile(arguments.freeze, arguments.manifest, arguments.output)
    print(report["all_calls"])
    print("Process peak RSS MiB:", report["process_peak_rss_mib"])


if __name__ == "__main__":
    main()
