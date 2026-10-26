"""Evaluate the actual five-model photo-plus-calibration development pipeline."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from oneshotscan.aspect_training import material_dimensions
from oneshotscan.calibration import UVDOC_CAPTURE_SOURCE, uvdoc_intrinsics
from oneshotscan.compact_grid_training import canonical_labels, resize_label
from oneshotscan.data import read_rgb, write_json, write_rgb
from oneshotscan.resample import bilinear_samples, resample
from oneshotscan.rgb_data import INPUT_HW, RGBPages
from oneshotscan.scanner import PhotoScanner, ScanModelAssets, save_scan


METRIC_HW = (177, 121)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)) if len(values) else None,
        "p95": float(np.quantile(values, 0.95)) if len(values) else None,
        "maximum": float(np.max(values)) if len(values) else None,
    }


def prediction_overlay(image, boundary, grid):
    preview = Image.fromarray(np.rint(image * 255).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(preview)

    for row in grid[::3]:
        draw.line([tuple(point) for point in row], fill=(230, 0, 180), width=1)

    for column in grid[:, ::3].transpose(1, 0, 2):
        draw.line([tuple(point) for point in column], fill=(230, 0, 180), width=1)

    contour = boundary[:: max(1, len(boundary) // 160)]
    draw.line(
        [tuple(point) for point in contour] + [tuple(contour[0])], fill=(0, 220, 40)
    )
    return preview


def evaluate(
    manifest,
    camera_metadata,
    output,
    *,
    device="cpu",
    limit=None,
    grid_checkpoint=None,
    aspect_checkpoint=None,
    correction_checkpoint=None,
    save_ids=(),
):
    manifest, camera_metadata, output = map(Path, (manifest, camera_metadata, output))

    if output.exists() or output.is_symlink():
        raise FileExistsError("Photo-scanner evaluation needs a fresh output directory")

    pages = RGBPages(manifest, "validation")
    count = len(pages) if limit is None else min(limit, len(pages))

    if count < 1:
        raise ValueError("Photo-scanner evaluation needs validation photographs")

    # Model loading and camera metadata are independent of geometry labels.
    assets = ScanModelAssets()

    if grid_checkpoint is not None:
        assets = replace(assets, grid=Path(grid_checkpoint))

    if aspect_checkpoint is not None:
        assets = replace(assets, aspect=Path(aspect_checkpoint))

    if correction_checkpoint is not None:
        assets = replace(assets, correction=Path(correction_checkpoint))

    requested_examples = set(save_ids)
    available_ids = {entry["id"] for entry in pages.entries[:count]}

    if requested_examples - available_ids:
        raise ValueError(
            "Requested examples must belong to the evaluated validation split"
        )

    scanner = PhotoScanner(assets, device=device)
    output.mkdir(parents=True)
    records, grid_errors, map_errors, aspect_errors, timings = [], [], [], [], []
    metric_y, metric_x = np.meshgrid(
        np.linspace(0, 1, METRIC_HW[0]), np.linspace(0, 1, METRIC_HW[1]), indexing="ij"
    )
    material = np.stack((metric_x, metric_y), axis=-1).reshape(-1, 2)
    protocol = {
        "schema": "oneshotscan-rgb-five-stage-validation-v1",
        "role": "development evaluation; not an independent test or phone benchmark",
        "manifest_sha256": sha256(manifest),
        "split": "validation",
        "input_contract": ["unmarked RGB photograph", "photo-pixel pinhole intrinsics"],
        "calibration_source": UVDOC_CAPTURE_SOURCE,
        "image_formation": "UVDoc ordinary RGB compositions with disjoint texture families",
        "metric_frame": "320-square composed input pixels",
        "metric_grid_hw": list(METRIC_HW),
        "failed_capture_error_px": 320.0,
        "device": device,
        "model_sha256": {**scanner.geometry.hashes, **scanner.lighting.hashes},
        "source_sha256": sha256(__file__),
        "pipeline_source_sha256": {
            str(source.relative_to(Path(__file__).resolve().parents[1])): sha256(source)
            for source in sorted(
                (Path(__file__).resolve().parents[1] / "src/oneshotscan").glob("*.py")
            )
        },
        "installation_assets": {name: str(path) for name, path in vars(assets).items()},
        "requested_examples": sorted(requested_examples),
        "ground_truth_in_scanner_inputs": False,
        "mobile_latency_measured": False,
    }
    write_json(output / "protocol.json", protocol)

    for index in range(count):
        entry = pages.entries[index]

        if entry["source_dataset"] != "uvdoc-raw":
            raise ValueError("This calibrated capture adapter currently requires UVDoc")

        metadata_path = camera_metadata / (entry["id"] + ".json")
        metadata = json.loads(metadata_path.read_text())
        intrinsics = uvdoc_intrinsics(metadata, INPUT_HW)
        image, target_mask, annotation_xy, camera = pages.composition(
            index, intrinsics=intrinsics
        )
        record = {"id": entry["id"], "camera_metadata_sha256": sha256(metadata_path)}

        try:
            # Only these two capture inputs reach any of the five stages.
            result = scanner.scan(image, camera)
        except ValueError as error:
            record.update(status="rejected", reason=str(error))
            grid_errors.extend([320.0] * (45 * 31))
            map_errors.extend([320.0] * int(np.prod(METRIC_HW)))
            records.append(record)
            write_json(output / "records.json", records)
            print(json.dumps(record), flush=True)
            continue

        # Annotation-derived quantities enter only the scoring path below.
        truth, shape = canonical_labels(annotation_xy, pages.samples[index]["xyz"])
        width, height = material_dimensions(shape)
        ratio = width / height
        aspect_error = abs(result["aspect"]["width_over_height"] / ratio - 1)
        predicted_grid = result["grid"]["xy"]
        expected_grid = resize_label(truth).numpy().transpose(1, 2, 0)
        errors = np.linalg.norm(predicted_grid - expected_grid, axis=-1)
        grid_errors.extend(errors.ravel())
        backward = result["restoration"].backward
        query = material * (np.asarray(backward.valid.shape[::-1]) - 1)
        mapped, inside = bilinear_samples(backward.xy, query)
        valid, _ = bilinear_samples(backward.valid.astype(float), query)
        reference, _ = bilinear_samples(
            truth, material * (np.asarray(truth.shape[1::-1]) - 1)
        )
        dense_error = np.linalg.norm(mapped - reference, axis=-1)
        dense_error[~inside | (valid < 0.999)] = 320
        map_errors.extend(dense_error)
        aspect_errors.append(aspect_error)
        timings.append(result["diagnostics"]["timing_ms"]["complete_pipeline"])
        predicted_mask = result["boundary"]["mask"]
        expected_mask = target_mask >= 0.5
        intersection = int((predicted_mask & expected_mask).sum())
        union = int((predicted_mask | expected_mask).sum())
        replay = resample(image, backward)
        source_exact = np.array_equal(replay.image, result["restoration"].result.image)
        corrected = result["illumination"]
        gain_replay = np.clip(replay.image * corrected.gain, 0, 1)
        gain_replay[~corrected.valid] = replay.image[~corrected.valid]
        gain_exact = np.array_equal(gain_replay, corrected.image)

        if not source_exact or not gain_exact:
            raise AssertionError(
                "Source-pixel or illumination-gain replay changed output"
            )

        record.update(
            status="ok",
            predicted_width_over_height=result["aspect"]["width_over_height"],
            reference_width_over_height=float(ratio),
            relative_aspect_error=float(aspect_error),
            boundary_iou=intersection / max(union, 1),
            true_page_mask_recall=intersection / max(int(expected_mask.sum()), 1),
            predicted_page_mask_precision=intersection
            / max(int(predicted_mask.sum()), 1),
            grid_error_source_px=distribution(errors.ravel()),
            map_error_source_px=distribution(dense_error),
            map_recall_3px=float((dense_error <= 3).mean()),
            output_hw=list(backward.valid.shape),
            timing_ms=result["diagnostics"]["timing_ms"],
            source_pixel_replay_exact=source_exact,
            illumination_gain_replay_exact=gain_exact,
            predicted_page_footprint_coverage=backward.diagnostics[
                "predicted_mask_footprint_coverage"
            ],
        )

        if index < 8 or entry["id"] in requested_examples:
            example = output / "examples" / entry["id"]
            save_scan(example, result)
            write_rgb(example / "input.png", image)
            write_json(example / "intrinsics.json", camera.tolist())
            prediction_overlay(
                image, result["boundary"]["contour_xy"], predicted_grid
            ).save(example / "predicted-grid.png")

        records.append(record)
        write_json(output / "records.json", records)
        print(json.dumps(record), flush=True)

    accepted = [record for record in records if record["status"] == "ok"]
    report = {
        "protocol": protocol,
        "captures": len(records),
        "accepted": len(accepted),
        "rejected": len(records) - len(accepted),
        "grid_error_source_px_all_captures": distribution(grid_errors),
        "map_error_source_px_all_captures": distribution(map_errors),
        "all_capture_map_recall_3px": float((np.asarray(map_errors) <= 3).mean()),
        "relative_aspect_error_accepted": distribution(aspect_errors),
        "complete_pipeline_ms_accepted": distribution(timings),
        "all_source_replay_exact": all(
            item["source_pixel_replay_exact"] for item in accepted
        ),
        "all_gain_replay_exact": all(
            item["illumination_gain_replay_exact"] for item in accepted
        ),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--camera-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--grid-checkpoint", type=Path)
    parser.add_argument("--correction-checkpoint", type=Path)
    parser.add_argument("--aspect-checkpoint", type=Path)
    parser.add_argument("--save-id", action="append", default=[], dest="save_ids")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = evaluate(**vars(arguments))
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "per_sample"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
