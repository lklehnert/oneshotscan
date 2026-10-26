"""Evaluate photo-only scanning on held-out Doc3D/UVDoc development geometries."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry_metrics import (
    material_line_metrics,
    summarize_material_lines,
)
from oneshotscan.evaluation.photo_photometry import (
    score_photo_photometry,
    summarize_photo_photometry,
)
from oneshotscan.geometry.compact_grid_training import canonical_labels, resize_label
from oneshotscan.geometry.resample import bilinear_samples, resample
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets, save_scan


METRIC_HW = (177, 121)
GRID_HW = (45, 31)
ASPECT_REJECTION_ERROR = 24.0
NORMALIZED_REJECTION_ERROR = float(np.hypot(320, 320))
PROJECT = Path(__file__).resolve().parents[1]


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


def score_prediction(result, image, target_mask, annotation_xy, xyz, reference_fields):
    """Annotations enter this scoring function only after scanner inference."""
    truth, shape = canonical_labels(annotation_xy, xyz)
    width, height = material_dimensions(shape)
    ratio = width / height
    predicted_grid = resize_label(result["grid"]["xy"]).numpy().transpose(1, 2, 0)
    expected_grid = resize_label(truth).numpy().transpose(1, 2, 0)
    metric_scale = 320 / np.asarray(image.shape[1::-1])
    grid_delta = predicted_grid - expected_grid
    grid_source = np.linalg.norm(grid_delta, axis=-1)
    grid_normalized = np.linalg.norm(grid_delta * metric_scale, axis=-1)
    backward = result["restoration"].backward
    y, x = np.meshgrid(
        np.linspace(0, 1, METRIC_HW[0]), np.linspace(0, 1, METRIC_HW[1]), indexing="ij"
    )
    material = np.stack((x, y), axis=-1).reshape(-1, 2)
    mapped, inside = bilinear_samples(
        backward.xy, material * (np.asarray(backward.valid.shape[::-1]) - 1)
    )
    valid, _ = bilinear_samples(
        backward.valid.astype(float),
        material * (np.asarray(backward.valid.shape[::-1]) - 1),
    )
    reference, _ = bilinear_samples(
        truth, material * (np.asarray(truth.shape[1::-1]) - 1)
    )
    delta = mapped - reference
    dense_source = np.linalg.norm(delta, axis=-1)
    dense_normalized = np.linalg.norm(delta * metric_scale, axis=-1)
    missing = ~inside | (valid < 0.999)
    dense_source[missing] = np.hypot(*image.shape[:2])
    dense_normalized[missing] = NORMALIZED_REJECTION_ERROR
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
        raise AssertionError("Source-pixel or illumination-gain replay changed output")

    record = {
        "status": "ok",
        "predicted_width_over_height": result["aspect"]["width_over_height"],
        "reference_width_over_height": float(ratio),
        "relative_aspect_error": abs(result["aspect"]["width_over_height"] / ratio - 1),
        "boundary_iou": intersection / max(union, 1),
        "true_page_mask_recall": intersection / max(int(expected_mask.sum()), 1),
        "predicted_page_mask_precision": intersection
        / max(int(predicted_mask.sum()), 1),
        "grid_error_source_px": distribution(grid_source.ravel()),
        "grid_error_320eq_px": distribution(grid_normalized.ravel()),
        "map_error_source_px": distribution(dense_source),
        "map_error_320eq_px": distribution(dense_normalized),
        "map_recall_3_source_px": float((dense_source <= 3).mean()),
        "map_recall_3_320eq_px": float((dense_normalized <= 3).mean()),
        "material_lines": material_line_metrics(backward, truth),
        "output_hw": list(backward.valid.shape),
        "timing_ms": result["diagnostics"]["timing_ms"],
        "source_pixel_replay_exact": source_exact,
        "illumination_gain_replay_exact": gain_exact,
        "predicted_page_footprint_coverage": backward.diagnostics[
            "predicted_mask_footprint_coverage"
        ],
    }

    if reference_fields is not None:
        photometry, _, _ = score_photo_photometry(
            result["restoration"].result.image,
            corrected.image,
            result["restoration"].result.valid,
            backward,
            reference_fields,
        )
        record["photometry"] = photometry

    errors = {
        "grid_source": grid_source.ravel(),
        "grid_normalized": grid_normalized.ravel(),
        "dense_source": dense_source,
        "dense_normalized": dense_normalized,
    }
    return record, errors


def rejected_errors(image):
    diagonal = float(np.hypot(*image.shape[:2]))
    return {
        "grid_source": np.full(np.prod(GRID_HW), diagonal),
        "grid_normalized": np.full(np.prod(GRID_HW), NORMALIZED_REJECTION_ERROR),
        "dense_source": np.full(np.prod(METRIC_HW), diagonal),
        "dense_normalized": np.full(np.prod(METRIC_HW), NORMALIZED_REJECTION_ERROR),
    }


def evaluate(
    manifest,
    output,
    *,
    model_directory=None,
    device="cpu",
    limit=None,
    grid_checkpoint=None,
    grid_backend="forward",
    aspect_checkpoint=None,
    roi_checkpoint=None,
    lighting_checkpoint=None,
    correction_checkpoint=None,
    save_ids=(),
    native_rgb_root=None,
    only_ids=(),
):
    manifest, output = map(Path, (manifest, output))

    if output.exists() or output.is_symlink():
        raise FileExistsError("Photo-scanner evaluation needs a fresh output directory")

    pages = RGBPages(manifest, "validation")
    count = len(pages) if limit is None else min(limit, len(pages))

    if count < 1:
        raise ValueError("Photo-scanner evaluation needs validation photographs")

    indices = list(range(count))

    if only_ids:
        available = {pages.entries[index]["id"] for index in indices}

        if set(only_ids) - available:
            raise ValueError("Selected captures must belong to the validation split")

        indices = [i for i in indices if pages.entries[i]["id"] in set(only_ids)]

    assets = (
        ScanModelAssets()
        if model_directory is None
        else ScanModelAssets.from_directory(model_directory)
    )
    overrides = {
        "grid": grid_checkpoint,
        "aspect": aspect_checkpoint,
        "roi": roi_checkpoint,
        "lighting": lighting_checkpoint,
        "correction": correction_checkpoint,
    }
    assets = replace(
        assets,
        **{name: Path(path) for name, path in overrides.items() if path is not None},
    )
    requested_examples = set(save_ids)
    available_ids = {pages.entries[index]["id"] for index in indices}

    if requested_examples - available_ids:
        raise ValueError("Requested examples must belong to the validation split")

    scanner = PhotoScanner(assets, device=device, grid_backend=grid_backend)
    output.mkdir(parents=True)
    protocol = {
        "schema": "oneshotscan-photo-only-validation-v2",
        "role": "development evaluation; validation data have been used for model selection",
        "manifest_sha256": sha256(manifest),
        "split": "validation",
        "input_contract": ["unmarked RGB photograph"],
        "image_formation": "UVDoc ordinary RGB compositions with disjoint texture families",
        "native_rgb_composition": native_rgb_root is not None,
        "pixels_upscaled_from_320_composition": False,
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y each scaled to a 320-pixel extent",
        "metric_grid_hw": list(METRIC_HW),
        "line_metric": "inverse annotated coordinate traces; 1000-pixel output long edge",
        "official_uvdoc_line_metric": False,
        "failed_capture_error": "input diagonal for source pixels; 320-square diagonal for normalized errors",
        "device": device,
        "grid_backend": grid_backend,
        "model_sha256": {**scanner.geometry.hashes, **scanner.lighting.hashes},
        "source_sha256": sha256(__file__),
        "pipeline_source_sha256": {
            str(source.relative_to(PROJECT)): sha256(source)
            for source in sorted((PROJECT / "src/oneshotscan").rglob("*.py"))
        },
        "installation_assets": {name: str(path) for name, path in vars(assets).items()},
        "requested_examples": sorted(requested_examples),
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_used": False,
        "mobile_latency_measured": False,
    }
    write_json(output / "protocol.json", protocol)
    records = []
    pooled = {name: [] for name in rejected_errors(np.zeros((32, 32, 3)))}

    for index in indices:
        entry = pages.entries[index]
        reference_fields = None
        receipt = None

        if native_rgb_root is None:
            image, target_mask, annotation_xy, reference_fields = pages.composition(
                index, return_reference=True
            )
        else:
            image, target_mask, annotation_xy, receipt = native_validation_composition(
                pages, index, native_rgb_root
            )

        record = {
            "id": entry["id"],
            "input_hw": list(image.shape[:2]),
            "native_composition": receipt,
        }

        try:
            # The entire scanner receives one photograph and no annotation fields.
            result = scanner.scan(image)
        except ValueError as error:
            record.update(
                status="rejected",
                reason=str(error),
                relative_aspect_error=ASPECT_REJECTION_ERROR,
            )
            errors = rejected_errors(image)
        else:
            measured, errors = score_prediction(
                result,
                image,
                target_mask,
                annotation_xy,
                pages.samples[index]["xyz"],
                reference_fields,
            )
            record.update(measured)

            if len(records) < 8 or entry["id"] in requested_examples:
                example = output / "examples" / entry["id"]
                save_scan(example, result)
                write_rgb(example / "input.png", image)
                prediction_overlay(
                    image, result["boundary"]["contour_xy"], result["grid"]["xy"]
                ).save(example / "predicted-grid.png")

        for name, values in errors.items():
            pooled[name].extend(values.tolist())

        records.append(record)
        write_json(output / "records.json", records)
        print(json.dumps(record), flush=True)

    accepted = [record for record in records if record["status"] == "ok"]
    report = {
        "protocol": protocol,
        "captures": len(records),
        "accepted": len(accepted),
        "rejected": len(records) - len(accepted),
        "grid_error_source_px_all_captures": distribution(pooled["grid_source"]),
        "grid_error_320eq_px_all_captures": distribution(pooled["grid_normalized"]),
        "map_error_source_px_all_captures": distribution(pooled["dense_source"]),
        "map_error_320eq_px_all_captures": distribution(pooled["dense_normalized"]),
        "all_capture_map_recall_3_source_px": float(
            (np.asarray(pooled["dense_source"]) <= 3).mean()
        ),
        "all_capture_map_recall_3_320eq_px": float(
            (np.asarray(pooled["dense_normalized"]) <= 3).mean()
        ),
        "relative_aspect_error_all_captures": distribution(
            [record["relative_aspect_error"] for record in records]
        ),
        "material_lines": summarize_material_lines(records),
        "photometry": summarize_photo_photometry(records),
        "complete_pipeline_ms_accepted": distribution(
            [item["timing_ms"]["complete_pipeline"] for item in accepted]
        ),
        "all_source_replay_exact": bool(accepted)
        and all(item["source_pixel_replay_exact"] for item in accepted),
        "all_gain_replay_exact": bool(accepted)
        and all(item["illumination_gain_replay_exact"] for item in accepted),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-directory", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--native-rgb-root", type=Path)
    parser.add_argument("--only-id", action="append", default=[], dest="only_ids")
    parser.add_argument("--grid-checkpoint", type=Path)
    parser.add_argument(
        "--grid-backend",
        choices=("forward", "compact", "query", "reference"),
        default="forward",
    )
    parser.add_argument("--roi-checkpoint", type=Path)
    parser.add_argument("--lighting-checkpoint", type=Path)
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
