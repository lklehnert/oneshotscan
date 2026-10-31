"""Native-photo evaluation of complete RGB-only scanner objects."""

import argparse
import hashlib
import json
from pathlib import Path
import resource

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
    METRIC_HW,
    distribution,
    rejected_errors,
    score_geometry,
    summarize_geometry,
)


EXAMPLE_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def save_rgb_example(output, photo, result=None, *, reason=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_rgb(output / "input.png", photo)

    if result is None:
        write_json(
            output / "diagnostics.json", {"status": "rejected", "reason": reason}
        )
        return

    restoration = result["restoration"]
    backward = restoration.backward
    source_hw = photo.shape[:2]
    rounded = np.floor(backward.xy[backward.valid] + 0.5).astype(np.int64)
    inside = (
        (rounded[:, 0] >= 0)
        & (rounded[:, 0] < source_hw[1])
        & (rounded[:, 1] >= 0)
        & (rounded[:, 1] < source_hw[0])
    )
    rounded = rounded[inside]
    counts = np.bincount(
        rounded[:, 1] * source_hw[1] + rounded[:, 0], minlength=int(np.prod(source_hw))
    ).reshape(source_hw)
    density = np.log1p(counts).astype(np.float32)
    density /= max(float(density.max()), 1e-6)
    overlay = np.rint(photo * 255).astype(np.uint8)
    stride = max(1, round(max(backward.valid.shape) / 40))
    displayed_xy = backward.xy[::stride, ::stride]
    displayed_valid = backward.valid[::stride, ::stride]

    for point in displayed_xy[displayed_valid]:
        cv2.circle(
            overlay,
            tuple(np.rint(point).astype(int)),
            2,
            (245, 35, 30),
            -1,
            cv2.LINE_AA,
        )

    cues = np.asarray(
        result["diagnostics"].get("source_cue_xy", []), dtype=float
    ).reshape(-1, 2)
    cue_density = np.zeros(source_hw, dtype=np.float32)

    for point in cues:
        location = tuple(np.rint(point).astype(int))
        cv2.circle(overlay, location, 2, (25, 220, 65), -1, cv2.LINE_AA)
        cv2.circle(cue_density, location, 3, 1.0, -1)

    write_rgb(output / "sampled-points.png", overlay)
    write_rgb(output / "source-sampling-density.png", density)
    write_rgb(output / "constraint-cue-density.png", cue_density)
    write_rgb(
        output / "predicted-page-mask.png", result["boundary"]["mask"].astype(float)
    )
    write_rgb(output / "scan.png", restoration.result.image)
    write_rgb(output / "illumination.png", np.clip(restoration.illumination, 0, 1))
    write_rgb(output / "corrected.png", restoration.corrected)
    np.savez_compressed(
        output / "geometry.npz",
        grid=result["grid"]["xy"],
        backward_xy=backward.xy,
        backward_valid=backward.valid,
        source_sample_counts=counts,
        displayed_sample_xy=displayed_xy,
        displayed_sample_valid=displayed_valid,
        constraint_cue_source_xy=cues,
        illumination=restoration.illumination,
        **result.get("geometry_parameters", {}),
    )
    write_json(
        output / "diagnostics.json",
        {
            "status": "ok",
            "scanner": result["diagnostics"],
            "sampling_display": {
                "red_points": "actual backward-map coordinates at the stored output stride",
                "green_points": "actual source locations used as geometric observations",
                "density": "log1p count of rounded valid sampling addresses per source pixel",
                "output_stride": stride,
                "uses_learned_heatmap": False,
            },
            "raw_illumination_array": "geometry.npz:illumination; PNG clipped for display",
        },
    )


def target_status(report):
    measured = report["map_error_source_px_all_captures"]
    complete = (
        report["captures"] == 126 and report["protocol"]["complete_validation_split"]
    )
    return {
        "frame": "native source-photo pixels, including failures and unsupported points",
        "median_below_px": 1.0,
        "p95_below_px": 2.0,
        "achieved": bool(
            complete and measured["median"] < 1.0 and measured["p95"] < 2.0
        ),
    }


def summarize_rgb_captures(protocol, records, pooled, pooled_regions):
    """Summarize original errors, keeping absent total timings explicitly missing."""
    accepted = [record for record in records if record["status"] == "ok"]
    total_timings = [
        record["timing_ms"]["geometry_total"]
        for record in accepted
        if "geometry_total" in record["timing_ms"]
    ]
    report = {
        "protocol": protocol,
        **summarize_geometry(records, pooled),
        "mapping_regions": summarize_mapping_regions(records, pooled_regions),
        "geometry_total_ms_accepted": distribution(total_timings),
        "geometry_total_timed_captures": len(total_timings),
        "geometry_total_untimed_captures": len(accepted) - len(total_timings),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "resource_scope": "current evaluator process; earlier resumed workers excluded",
        "per_sample": records,
    }
    report["target"] = target_status(report)
    return report


def evaluate_rgb_scanner(scanner, manifest, native_rgb_root, output, *, resume=False):
    manifest, output = Path(manifest), Path(output)
    pages = RGBPages(manifest, "validation")

    if len(pages) != 126 or len({entry["id"] for entry in pages.entries}) != 126:
        raise ValueError(
            "Complete scanner evaluation requires the fixed 126 unique captures"
        )

    available = {entry["id"] for entry in pages.entries}

    if not set(EXAMPLE_IDS) <= available:
        raise ValueError("The fixed comparison examples are missing")

    package = Path(__file__).resolve().parents[1]
    protocol = {
        "schema": "oneshotscan-rgb-scanner-native-evaluation-v1",
        "role": "repeatedly used development split; no unseen-data claim",
        "method": scanner.receipt,
        "manifest_sha256": sha256(manifest),
        "model_sha256": scanner.model_hashes,
        "input_contract": ["ordinary unmarked RGB photograph"],
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_supplied": False,
        "manual_page_dimensions_supplied": False,
        "composition_frame": "native-capture",
        "isotropic_augmentation": True,
        "metric_grid_hw": list(METRIC_HW),
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y each scaled to a 320-pixel extent",
        "pipeline_source_sha256": {
            str(path.relative_to(package)): sha256(path)
            for path in sorted(package.rglob("*.py"))
        },
        "selected_ids": [entry["id"] for entry in pages.entries],
        "saved_example_ids": list(EXAMPLE_IDS),
        "complete_validation_split": True,
        "exact_capture_recovery": True,
        "illumination_applied_before_geometry_scoring": False,
        "phone_latency_measured": False,
    }
    journal = GeometryEvaluationJournal(output, protocol, resume=resume)
    pooled = {name: [] for name in rejected_errors(np.zeros((32, 32, 3)))}
    pooled_regions = {}
    records = []

    for position, entry in enumerate(pages.entries):
        image, mask, xy, composition = native_validation_composition(
            pages, position, native_rgb_root, isotropic_augmentation=True
        )
        xyz = pages.samples[position]["xyz"]
        identity = capture_identity(entry["id"], image, xy, xyz, composition)
        recovered = journal.load(position, identity)

        if recovered is None:
            record = {
                "id": entry["id"],
                "input_hw": list(image.shape[:2]),
                "composition": composition,
            }

            try:
                result = scanner.scan(image)
            except ValueError as error:
                result = None
                record.update(
                    status="rejected",
                    reason=str(error),
                    relative_aspect_error=ASPECT_REJECTION_ERROR,
                )
                errors = rejected_errors(image)
            else:
                measured, errors = score_geometry(result, image, mask, xy, xyz)
                record.update(measured)
                record["method_diagnostics"] = result["diagnostics"]

            if entry["id"] in EXAMPLE_IDS:
                save_rgb_example(
                    output / "examples" / entry["id"],
                    image,
                    result,
                    reason=record.get("reason"),
                )
        else:
            record, errors = recovered

            if entry["id"] in EXAMPLE_IDS:
                if not (
                    output / "examples" / entry["id"] / "diagnostics.json"
                ).is_file():
                    raise ValueError("A committed comparison example is missing")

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
                    for key in ("id", "status", "reason")
                    if key in record
                }
            ),
            flush=True,
        )

    report = summarize_rgb_captures(protocol, records, pooled, pooled_regions)

    if hasattr(scanner, "resource_snapshot"):
        report["scanner_resources"] = scanner.resource_snapshot()

    write_json(output / "report.json", report)
    return report


def make_rgb_scanner(
    method,
    *,
    checkpoint=None,
    device="cpu",
    analysis_edge=640,
    maximum_evaluations=120,
    maximum_output_edge=4000,
):
    if method == "state-space":
        if checkpoint is None:
            raise ValueError("State-space inference requires a checkpoint")

        from oneshotscan.pipeline.state_space_scanner import StateSpaceScanner

        return StateSpaceScanner(
            checkpoint, device=device, maximum_output_edge=maximum_output_edge
        )

    if checkpoint is not None:
        raise ValueError("A weight-free scanner does not accept a checkpoint")

    if method in {"cylinder", "cylinder-boundary"}:
        from oneshotscan.pipeline.cylinder_scanner import CylinderScanner

        return CylinderScanner(
            use_content=method == "cylinder",
            maximum_evaluations=maximum_evaluations,
            maximum_output_edge=maximum_output_edge,
        )

    if method in {"whitespace", "whitespace-boundary"}:
        from oneshotscan.pipeline.whitespace_scanner import WhitespaceGeometryScanner

        return WhitespaceGeometryScanner(
            analysis_edge=analysis_edge,
            use_paths=method == "whitespace",
            maximum_output_edge=maximum_output_edge,
        )

    raise ValueError("Unknown complete RGB scanner method")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=(
            "state-space",
            "cylinder",
            "cylinder-boundary",
            "whitespace",
            "whitespace-boundary",
        ),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maximum-evaluations", type=int, default=120)
    parser.add_argument("--maximum-output-edge", type=int, default=4000)
    parser.add_argument("--analysis-edge", type=int, default=640)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    scanner = make_rgb_scanner(
        args.method,
        checkpoint=args.checkpoint,
        device=args.device,
        analysis_edge=args.analysis_edge,
        maximum_evaluations=args.maximum_evaluations,
        maximum_output_edge=args.maximum_output_edge,
    )
    report = evaluate_rgb_scanner(
        scanner, args.manifest, args.native_rgb_root, args.output, resume=args.resume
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
                    "target",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
