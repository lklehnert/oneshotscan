"""Native-photo evaluation for geometry flow and learned distortion energy."""

import argparse
import json
from pathlib import Path
import resource

import cv2
import numpy as np
import torch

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
from oneshotscan.evaluation.heuristic_geometry import EXAMPLE_IDS, file_sha256
from oneshotscan.evaluation.photo_geometry import (
    ASPECT_REJECTION_ERROR,
    METRIC_HW,
    distribution,
    rejected_errors,
    sample_grid,
    score_geometry,
    summarize_geometry,
)
from oneshotscan.pipeline.energy_scanner import EnergyGeometryScanner
from oneshotscan.pipeline.flow_scanner import FlowGeometryScanner
from oneshotscan.pipeline.mesh_scanner import MeshGeometryScanner
from oneshotscan.pipeline.incidence_scanner import IncidenceGeometryScanner


METHODS = {
    "geometry-flow": FlowGeometryScanner,
    "distortion-energy": EnergyGeometryScanner,
    "heuristic-mesh": MeshGeometryScanner,
    "heuristic-incidence": IncidenceGeometryScanner,
}


def save_prediction(output, photo, result=None, *, reason=None):
    """Show actual source samples and preserve the unmodified illumination array."""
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
    sampled_xy = backward.xy[backward.valid]
    bins = np.floor(sampled_xy + 0.5).astype(np.int64)
    in_frame = (
        (bins[:, 0] >= 0)
        & (bins[:, 0] < source_hw[1])
        & (bins[:, 1] >= 0)
        & (bins[:, 1] < source_hw[0])
    )
    bins = bins[in_frame]
    density = np.bincount(
        bins[:, 1] * source_hw[1] + bins[:, 0], minlength=int(np.prod(source_hw))
    ).reshape(source_hw)
    display_density = np.log1p(density).astype(np.float32)
    display_density /= max(float(display_density.max()), 1e-6)
    overlay = np.rint(np.clip(photo, 0, 1) * 255).astype(np.uint8)
    stride = max(1, round(max(backward.valid.shape) / 40))
    points = backward.xy[::stride, ::stride]
    valid = backward.valid[::stride, ::stride]

    for point in points[valid]:
        location = tuple(np.rint(point).astype(int))
        cv2.circle(overlay, location, 2, (245, 35, 30), -1, cv2.LINE_AA)

    centers = (
        result["diagnostics"]
        .get("energy_optimization", {})
        .get("patch_centers_material_uv", [])
    )
    patch_xy = np.empty((0, 2), dtype=float)

    if centers:
        patch_xy = sample_grid(result["grid"]["xy"], np.asarray(centers))

        for point in patch_xy:
            location = tuple(np.rint(point).astype(int))
            cv2.circle(overlay, location, 5, (25, 220, 65), 2, cv2.LINE_AA)

    cue_xy = np.asarray(
        result["diagnostics"].get("source_cue_xy", []), dtype=float
    ).reshape(-1, 2)
    cue_density = np.zeros(source_hw, dtype=np.float32)

    for point in cue_xy:
        location = tuple(np.rint(point).astype(int))
        cv2.circle(overlay, location, 2, (25, 220, 65), -1, cv2.LINE_AA)
        cv2.circle(cue_density, location, 3, 1.0, -1)

    if len(cue_xy):
        write_rgb(output / "constraint-cue-density.png", cue_density)

    write_rgb(output / "sampled-points.png", overlay)
    write_rgb(output / "source-sampling-density.png", display_density)
    write_rgb(
        output / "predicted-page-mask.png",
        result["boundary"]["mask"].astype(np.float32),
    )
    write_rgb(output / "scan.png", restoration.result.image)
    write_rgb(output / "illumination.png", np.clip(restoration.illumination, 0, 1))
    write_rgb(output / "corrected.png", restoration.corrected)
    np.savez_compressed(
        output / "geometry.npz",
        grid=result["grid"]["xy"],
        backward_xy=backward.xy,
        backward_valid=backward.valid,
        source_sample_counts=density,
        displayed_sample_xy=points,
        displayed_sample_valid=valid,
        energy_patch_center_xy=patch_xy,
        constraint_cue_source_xy=cue_xy,
        constraint_cue_density=cue_density,
        illumination=restoration.illumination,
        **result.get("geometry_parameters", {}),
    )
    write_json(
        output / "diagnostics.json",
        {
            "status": "ok",
            "scanner": result["diagnostics"],
            "sampling_display": {
                "red_points": "actual backward-map samples at the stored output stride",
                "green_rings": "candidate-energy centers; green dots mark detected drawing constraints",
                "output_stride": stride,
                "density_image": "log1p count of valid source samples per source pixel",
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


def evaluate_new_method(
    manifest,
    native_rgb_root,
    checkpoint,
    output,
    *,
    method,
    device="cpu",
    only_ids=(),
    save_ids=EXAMPLE_IDS,
    scanner_options=None,
    resume=False,
):
    """Score completed RGB-only inference; retain every fixed-protocol penalty."""
    if method not in METHODS:
        raise ValueError("Unknown fresh geometry evaluation method")

    manifest, output = Path(manifest), Path(output)
    options = dict(scanner_options or {})

    if method in {"heuristic-mesh", "heuristic-incidence"}:
        if checkpoint is not None:
            scanner_kind = method.removeprefix("heuristic-")
            raise ValueError(f"The non-ML {scanner_kind} scanner accepts no checkpoint")

        scanner = METHODS[method](device=device, **options)
    else:
        if checkpoint is None:
            raise ValueError("A completed checkpoint is required for a learned method")

        scanner = METHODS[method](checkpoint, device=device, **options)

    pages = RGBPages(manifest, "validation")
    available = {entry["id"] for entry in pages.entries}

    if len(pages) != 126 or len(available) != 126:
        raise ValueError("The fixed development protocol requires 126 unique captures")

    if (set(only_ids) | set(save_ids)) - available:
        raise ValueError("Selected examples must belong to the fixed development split")

    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if not only_ids or entry["id"] in only_ids
    ]
    package = Path(__file__).resolve().parents[1]
    protocol = {
        "schema": "oneshotscan-fresh-method-native-evaluation-v1",
        "method": method,
        "role": "repeatedly used development split; no unseen-data claim",
        "manifest_sha256": file_sha256(manifest),
        "checkpoint": scanner.receipt,
        "model_sha256": scanner.model_hashes,
        "input_contract": ["ordinary unmarked RGB photograph"],
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_supplied": False,
        "manual_page_dimensions_supplied": False,
        "uses_old_coarse_checkpoint": False,
        "composition_frame": "native-capture",
        "isotropic_augmentation": True,
        "metric_grid_hw": list(METRIC_HW),
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y each scaled to a 320-pixel extent",
        "scanner_options": options,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "pipeline_source_sha256": {
            str(path.relative_to(package)): file_sha256(path)
            for path in sorted(package.rglob("*.py"))
        },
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
    cuda_device = str(device).startswith("cuda")

    if cuda_device:
        torch.cuda.reset_peak_memory_stats(device)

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

            if entry["id"] in save_ids:
                save_prediction(
                    output / "examples" / entry["id"],
                    image,
                    result,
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
        "process_peak_rss_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
        * 1024,
        "cuda_peak_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if cuda_device else None
        ),
        "resource_scope": "current evaluator process; resumed earlier workers excluded",
        "per_sample": records,
    }
    report["target"] = target_status(report)
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=tuple(METHODS), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--maximum-iterations", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--only-id", action="append", default=[])
    parser.add_argument("--save-id", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    options = {}

    if args.maximum_iterations is not None:
        if args.method != "heuristic-mesh":
            parser.error("Only the non-ML mesh uses --maximum-iterations")

        options["maximum_iterations"] = args.maximum_iterations

    if args.steps is not None:
        if args.method == "heuristic-mesh":
            parser.error("The non-ML mesh uses --maximum-iterations, not --steps")

        options["steps"] = args.steps

    if args.seed is not None:
        if args.method != "geometry-flow":
            parser.error("Only geometry flow uses an inference sampling seed")

        options["seed"] = args.seed

    report = evaluate_new_method(
        args.manifest,
        args.native_rgb_root,
        args.checkpoint,
        args.output,
        method=args.method,
        device=args.device,
        only_ids=tuple(args.only_id),
        save_ids=tuple(args.save_id) or EXAMPLE_IDS,
        scanner_options=options,
        resume=args.resume,
    )
    print(
        json.dumps({key: value for key, value in report.items() if key != "per_sample"})
    )


if __name__ == "__main__":
    main()
