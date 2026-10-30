"""Native-photo evaluation of the fresh untrained and learned metric scanners."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from oneshotscan.data.io import write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.geometry_recovery import (
    GeometryEvaluationJournal,
    capture_identity,
)
from oneshotscan.evaluation.geometry_regions import (
    add_mapping_regions,
    summarize_mapping_regions,
)
from oneshotscan.evaluation.photo_geometry import (
    ASPECT_REJECTION_ERROR,
    METRIC_HW,
    distribution,
    rejected_errors,
    score_geometry,
    summarize_geometry,
)
from oneshotscan.pipeline.metric_scanner import (
    LearnedMetricScanner,
    scan_spectral_metric,
)


FIXED_MANIFEST_SHA256 = (
    "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
)
COMMON_CASES = ("08_00010_1", "08_00018_1", "10_00041_1")


def _source_hashes():
    package = Path(__file__).resolve().parents[1]
    names = [
        "evaluation/metric_geometry.py",
        "evaluation/photo_geometry.py",
        "evaluation/photo_geometry_metrics.py",
        "evaluation/geometry_regions.py",
        "evaluation/geometry_recovery.py",
        "data/native_rgb_data.py",
        "data/rgb_data.py",
        "geometry/contrast_outline.py",
        "geometry/metric_rectangle.py",
        "geometry/spectral_metric.py",
        "geometry/metric_estimator.py",
        "pipeline/metric_scanner.py",
        "pipeline/geometry_result.py",
    ]
    return {name: file_hash(package / name) for name in names}


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def export_metric_example(directory, identifier, photo, result, record):
    directory.mkdir(parents=True, exist_ok=True)
    prefix = directory / identifier
    files = []
    input_path = prefix.with_name(identifier + "-input.png")
    write_rgb(input_path, photo)
    files.append(input_path)

    if result is not None:
        restoration = result["restoration"]
        for suffix, image in (
            ("scan.png", restoration.result.image),
            ("corrected.png", restoration.corrected),
            ("illumination-view.png", np.clip(restoration.illumination, 0, 1)),
        ):
            path = prefix.with_name(identifier + "-" + suffix)
            write_rgb(path, image)
            files.append(path)

        illumination = prefix.with_name(identifier + "-illumination-raw.npy")
        np.save(illumination, restoration.illumination, allow_pickle=False)
        files.append(illumination)
        metric = result["metric"]
        evidence = prefix.with_name(identifier + "-metric-evidence.npz")
        np.savez_compressed(
            evidence, **{name: np.asarray(value) for name, value in metric.items()}
        )
        files.append(evidence)
        values = np.linalg.norm(metric["log_metric"], axis=-1)
        values = cv2.resize(values, photo.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        colors = (
            cv2.applyColorMap(
                np.rint(np.clip(values / 2, 0, 1) * 255).astype(np.uint8),
                cv2.COLORMAP_VIRIDIS,
            )[..., ::-1].astype(np.float32)
            / 255
        )
        heatmap = prefix.with_name(identifier + "-metric-magnitude.png")
        write_rgb(heatmap, 0.55 * photo + 0.45 * colors)
        files.append(heatmap)
        sampled = photo.copy()

        for point in metric["sampled_source_xy"].reshape(-1, 2):
            cv2.circle(
                sampled, tuple(np.rint(point).astype(int)), 1, (1.0, 0.1, 0.05), -1
            )

        samples = prefix.with_name(identifier + "-actual-metric-samples.png")
        write_rgb(samples, sampled)
        files.append(samples)
        grid = prefix.with_name(identifier + "-source-grid.npz")
        np.savez_compressed(grid, source_xy=result["grid"]["xy"])
        files.append(grid)

    status = prefix.with_name(identifier + "-status.json")
    _atomic_json(status, record)
    files.append(status)
    return [
        {"path": str(path), "name": path.name, "sha256": file_hash(path)}
        for path in files
    ]


def _rejection_record(identifier, exception, elapsed):
    return {
        "id": identifier,
        "status": "rejected",
        "reason": type(exception).__name__ + ": " + str(exception),
        "relative_aspect_error": ASPECT_REJECTION_ERROR,
        "boundary_iou": 0.0,
        "true_page_mask_recall": 0.0,
        "predicted_page_mask_precision": 0.0,
        "predicted_page_footprint_coverage": 0.0,
        "source_pixel_replay_exact": None,
        "timing_ms": {"total": elapsed * 1000},
    }


def evaluate_metric_geometry(
    manifest,
    rgb_root,
    output,
    *,
    backend="spectral",
    checkpoint=None,
    checkpoint_sha256=None,
    device="cuda",
    case_ids=None,
    mesh_hw=(129, 97),
    maximum_output_edge=4000,
    resume=False,
):
    if backend not in {"spectral", "isotropic-control", "learned"}:
        raise ValueError("Unknown intrinsic-metric evaluation backend")

    if backend == "learned" and checkpoint is None:
        raise ValueError("Learned metric evaluation requires its selected checkpoint")

    cv2.setNumThreads(1)
    started = time.monotonic()
    source_hashes = _source_hashes()
    pages = RGBPages(manifest, "validation")
    ids = [entry["id"] for entry in pages.entries]

    if len(ids) != 126 or len(set(ids)) != 126:
        raise ValueError(
            "This evaluator requires the complete fixed 126-capture source split"
        )

    if case_ids is None:
        positions = list(range(len(pages)))
    else:
        wanted = set(case_ids)

        if not wanted or len(wanted) != len(case_ids) or not wanted <= set(ids):
            raise ValueError(
                "Probe IDs must be unique and belong to the fixed source split"
            )

        positions = [
            index for index, identifier in enumerate(ids) if identifier in wanted
        ]

    full_split = len(positions) == 126 and file_hash(manifest) == FIXED_MANIFEST_SHA256
    model_sha256 = None
    training_captures = None

    if backend == "learned":
        scanner = LearnedMetricScanner(
            checkpoint,
            device=device,
            expected_sha256=checkpoint_sha256,
            mesh_hw=mesh_hw,
            maximum_output_edge=maximum_output_edge,
        )
        model_sha256 = scanner.checkpoint_sha256
        training_captures = scanner.training_captures

        if device == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats()
    else:

        def scanner(photo):
            return scan_spectral_metric(
                photo,
                metric_method=backend,
                mesh_hw=mesh_hw,
                maximum_output_edge=maximum_output_edge,
            )

    protocol = {
        "schema": "oneshotscan-native-intrinsic-metric-evaluation-v1",
        "backend": backend,
        "manifest_sha256": file_hash(manifest),
        "source_sha256": source_hashes,
        "checkpoint_sha256": model_sha256,
        "training_captures": training_captures,
        "device": device if backend == "learned" else "cpu",
        "capture_ids": [ids[index] for index in positions],
        "full_fixed_development_split": full_split,
        "scoring_grid_hw": list(METRIC_HW),
        "mesh_hw": list(mesh_hw),
        "maximum_output_edge": maximum_output_edge,
        "native_composition": "original capture RGB and original texture pixels; isotropic augmentation",
        "inference_inputs": ["ordinary unmarked RGB"],
        "geometry_annotation_role": "composition synthesis, integrity checks and post-inference scoring only",
        "source_pixel_geometry": True,
        "rejection_penalty": "source-photo diagonal at every scoring point",
        "unsupported_point_policy": "same source-diagonal penalty; no filtering",
        "pixel_frames": ["native source-photo pixels", "320-square-equivalent pixels"],
        "quantile_aggregation": "all material scoring points pooled across all captures",
    }
    journal = GeometryEvaluationJournal(output, protocol, resume=resume)
    output = Path(output)
    pooled = {}
    region_pool = {}
    records = []
    reused = 0

    for position, index in enumerate(positions):
        identifier = ids[index]
        photo, mask, annotation_xy, composition = native_validation_composition(
            pages, index, rgb_root, isotropic_augmentation=True
        )

        if not composition["isotropic_augmentation"]:
            raise ValueError("The native compositor changed its source-frame protocol")

        xyz = pages.samples[index]["xyz"]
        identity = capture_identity(identifier, photo, annotation_xy, xyz, composition)
        cached = journal.load(position, identity)

        if cached is not None:
            record, errors = cached

            for artifact in record.get("example_artifacts", []):
                if file_hash(artifact["path"]) != artifact["sha256"]:
                    raise ValueError(
                        "A cached capture's example artifact is missing or changed"
                    )

            reused += 1
        else:
            inference_started = time.monotonic()
            result = None

            try:
                result = scanner(photo)
            except (ValueError, FloatingPointError) as exception:
                record = _rejection_record(
                    identifier, exception, time.monotonic() - inference_started
                )
                errors = rejected_errors(photo)
            else:
                record, errors = score_geometry(result, photo, mask, annotation_xy, xyz)
                record["id"] = identifier
                record["scanner_diagnostics"] = result["diagnostics"]

            record["composition"] = composition
            record["source_hw"] = list(photo.shape[:2])

            if identifier in COMMON_CASES:
                record["example_artifacts"] = export_metric_example(
                    output / "examples", identifier, photo, result, record
                )

            journal.save(position, identity, record, errors)

        add_mapping_regions(record, region_pool, annotation_xy, xyz, errors)
        records.append(record)

        for name, values in errors.items():
            pooled.setdefault(name, []).extend(values.tolist())

        print(
            json.dumps(
                {
                    "capture": position + 1,
                    "total": len(positions),
                    "id": identifier,
                    "status": record["status"],
                    "cached": cached is not None,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    if _source_hashes() != source_hashes:
        raise RuntimeError("Evaluation sources changed while scoring")

    summary = summarize_geometry(records, pooled)
    summary["map_error_regions"] = summarize_mapping_regions(records, region_pool)
    summary["timing_ms_all_captures"] = distribution(
        [record["timing_ms"]["total"] for record in records]
    )
    error = summary["map_error_source_px_all_captures"]
    eligible = full_split and (backend != "learned" or training_captures == 2111)
    summary["target"] = {
        "frame": "native source-photo pixels, including failures and unsupported points",
        "median_below_px": 1.0,
        "p95_below_px": 2.0,
        "eligible_full_protocol": eligible,
        "achieved": bool(eligible and error["median"] < 1 and error["p95"] < 2),
    }
    resources = {
        "evaluation_wall_seconds_this_invocation": time.monotonic() - started,
        "peak_process_ram_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "cuda_peak_allocated_bytes": 0,
        "reused_complete_captures": reused,
    }

    if backend == "learned" and device == "cuda":
        resources["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())

    report = {
        "schema": protocol["schema"],
        "protocol": protocol,
        "summary": summary,
        "resources": resources,
        "records": records,
        "development_set_scope": "repeatedly used for development; these scores do not establish unseen-data generalization",
        "example_metric_view": "log-metric magnitude clipped to 0..2, projected to photo coordinates; raw tensors retain their declared inference frame",
        "illumination_scope": "classical encoded-RGB bright-pixel envelope; raw numeric field retained",
    }
    _atomic_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--backend",
        choices=("spectral", "isotropic-control", "learned"),
        default="spectral",
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--case-id", action="append", dest="case_ids")
    parser.add_argument("--maximum-output-edge", type=int, default=4000)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    report = evaluate_metric_geometry(**vars(arguments))
    path = Path(arguments.output) / "report.json"
    print("REPORT", str(path), flush=True)
    print("REPORT_SHA256", file_hash(path), flush=True)
    print("RESULT", json.dumps(report["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
