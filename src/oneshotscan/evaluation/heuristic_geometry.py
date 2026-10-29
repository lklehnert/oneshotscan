"""Native-capture evaluation for the independent non-ML scanner."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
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
    GRID_HW,
    METRIC_HW,
    distribution,
    rejected_errors,
    score_geometry,
    summarize_geometry,
)
from oneshotscan.pipeline.heuristic_scanner import scan_heuristic


EXAMPLE_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def scoreable_result(scan):
    """Adapt completed inference to the shared post-inference metric contract."""
    milliseconds = scan.diagnostics["total_seconds"] * 1000
    return {
        "grid": {"xy": scan.geometry.camera.grid(GRID_HW)},
        "boundary": {"mask": scan.evidence.mask},
        "aspect": {"width_over_height": scan.diagnostics["width_over_height"]},
        "restoration": SimpleNamespace(
            backward=scan.backward,
            result=SimpleNamespace(image=scan.scan),
        ),
        "diagnostics": {"timing_ms": {"geometry_total": milliseconds}},
    }


def save_example(output, image, scan=None, *, reason=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_rgb(output / "input.png", image)

    if scan is None:
        write_json(
            output / "diagnostics.json", {"status": "rejected", "reason": reason}
        )
        return

    overlay = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    contour = np.rint(scan.evidence.contour).astype(np.int32)
    cv2.polylines(overlay, [contour], True, (30, 210, 60), 2, cv2.LINE_AA)
    heatmap = np.zeros(image.shape[:2], dtype=np.float32)

    for trace in scan.evidence.traces:
        points = np.rint(trace.xy).astype(np.int32)
        cv2.polylines(overlay, [points], False, (255, 130, 20), 1, cv2.LINE_AA)

        for x, y in points:
            cv2.circle(overlay, (int(x), int(y)), 3, (245, 20, 30), -1)
            cv2.circle(heatmap, (int(x), int(y)), 5, float(trace.score), -1)

    for index, corner in enumerate(scan.evidence.corners):
        point = tuple(np.rint(corner).astype(int))
        cv2.circle(overlay, point, 6, (30, 60, 255), -1)
        cv2.putText(
            overlay, str(index), point, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )

    write_rgb(output / "sampled-points.png", overlay)
    write_rgb(output / "trace-scores.png", heatmap)
    write_rgb(output / "scan.png", scan.scan)
    write_rgb(output / "illumination.png", np.clip(scan.illumination, 0, 1))
    write_rgb(output / "corrected.png", scan.corrected)
    np.savez_compressed(
        output / "geometry.npz",
        grid=scan.geometry.camera.grid(METRIC_HW),
        trace_scores=heatmap,
        illumination=scan.illumination,
        **{
            f"camera_{key}": value
            for key, value in asdict(scan.geometry.camera).items()
        },
    )
    write_json(
        output / "diagnostics.json",
        {
            "status": "ok",
            "evidence": scan.evidence.diagnostics,
            "geometry": scan.geometry.diagnostics,
            "scanner": scan.diagnostics,
            "trace_score_display": "scores at actual detected component samples; no learned heatmap",
            "raw_illumination_array": "geometry.npz:illumination; PNG clipped only for display",
        },
    )


def evaluate_heuristic(
    manifest,
    native_rgb_root,
    output,
    *,
    only_ids=(),
    save_ids=EXAMPLE_IDS,
    resume=False,
    scanner_options=None,
):
    """Keep every fixed-lattice point and all upstream failures in the score."""
    manifest = Path(manifest)
    output = Path(output)
    options = dict(scanner_options or {})
    pages = RGBPages(manifest, "validation")
    available = {entry["id"] for entry in pages.entries}

    if not len(pages) == 126:
        raise ValueError("The frozen development protocol requires 126 captures")

    if (set(only_ids) | set(save_ids)) - available:
        raise ValueError("Examples must belong to the fixed development split")

    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if not only_ids or entry["id"] in only_ids
    ]
    package = Path(__file__).resolve().parents[1]
    source_hashes = {
        str(path.relative_to(package)): file_sha256(path)
        for path in sorted(package.rglob("*.py"))
    }
    protocol = {
        "schema": "oneshotscan-heuristic-ribbon-native-v1",
        "role": "development validation used for method comparison",
        "manifest_sha256": file_sha256(manifest),
        "input_contract": ["ordinary unmarked RGB photograph"],
        "composition_frame": "native-capture",
        "isotropic_augmentation": True,
        "metric_grid_hw": list(METRIC_HW),
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y each scaled to a 320-pixel extent",
        "model_sha256": {},
        "uses_learned_weights": False,
        "camera_intrinsics_supplied": False,
        "camera_model": "estimated focal length and pose; centered principal point",
        "ground_truth_in_scanner_inputs": False,
        "training_captures": 0,
        "scanner_options": options,
        "pipeline_source_sha256": source_hashes,
        "selected_ids": [pages.entries[index]["id"] for index in indices],
        "saved_example_ids": sorted(set(save_ids)),
        "complete_validation_split": len(indices) == 126,
        "exact_capture_recovery": True,
        "illumination_applied_before_geometry_scoring": False,
        "phone_latency_measured": False,
    }
    journal = GeometryEvaluationJournal(output, protocol, resume=resume)
    pooled = {name: [] for name in rejected_errors(np.zeros((32, 32, 3)))}
    pooled_regions = {}
    records = []

    for position, index in enumerate(indices):
        entry = pages.entries[index]
        image, mask, xy, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        xyz = pages.samples[index]["xyz"]
        identity = capture_identity(entry["id"], image, xy, xyz, composition)
        recovered = journal.load(position, identity)

        if recovered is None:
            record = {
                "id": entry["id"],
                "input_hw": list(image.shape[:2]),
                "composition": composition,
            }

            try:
                scan = scan_heuristic(image, **options)
            except ValueError as error:
                scan = None
                record.update(
                    status="rejected",
                    reason=str(error),
                    relative_aspect_error=ASPECT_REJECTION_ERROR,
                )
                errors = rejected_errors(image)
            else:
                measured, errors = score_geometry(
                    scoreable_result(scan), image, mask, xy, xyz
                )
                record.update(measured)
                record["heuristic_evidence"] = scan.evidence.diagnostics
                record["physical_fit"] = scan.geometry.diagnostics

            if entry["id"] in save_ids:
                save_example(
                    output / "examples" / entry["id"],
                    image,
                    scan,
                    reason=record.get("reason"),
                )
        else:
            record, errors = recovered

            if entry["id"] in save_ids:
                example = output / "examples" / entry["id"] / "diagnostics.json"

                if not example.is_file():
                    raise ValueError(
                        "A committed example is missing; use a fresh output"
                    )

        add_mapping_regions(record, pooled_regions, xy, xyz, errors)

        if recovered is None:
            journal.save(position, identity, record, errors)

        for name, values in errors.items():
            pooled[name].extend(values.tolist())

        records.append(record)
        write_json(output / "records.json", records)
        print(
            json.dumps(
                {
                    key: record[key]
                    for key in ("id", "status", "reason", "map_error_source_px")
                    if key in record
                }
            ),
            flush=True,
        )

    accepted = [record for record in records if record["status"] == "ok"]
    report = {
        "protocol": protocol,
        **summarize_geometry(records, pooled),
        "mapping_regions": summarize_mapping_regions(records, pooled_regions),
        "geometry_total_ms_accepted": distribution(
            [record["timing_ms"]["geometry_total"] for record in accepted]
        ),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only-id", action="append", default=[])
    parser.add_argument("--save-id", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strips", type=int, default=16)
    parser.add_argument("--max-nfev", type=int, default=180)
    parser.add_argument("--feature-edge", type=int, default=1400)
    arguments = parser.parse_args()
    report = evaluate_heuristic(
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
        only_ids=tuple(arguments.only_id),
        save_ids=tuple(arguments.save_id) if arguments.save_id else EXAMPLE_IDS,
        resume=arguments.resume,
        scanner_options={
            "strips": arguments.strips,
            "max_nfev": arguments.max_nfev,
            "feature_edge": arguments.feature_edge,
        },
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "captures",
                    "accepted",
                    "rejected",
                    "map_error_source_px_all_captures",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
