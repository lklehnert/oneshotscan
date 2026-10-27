"""Evaluate photo-only scanning on held-out Doc3D/UVDoc development geometries."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import (
    ASPECT_REJECTION_ERROR,
    METRIC_HW,
    distribution,
    rejected_errors,
    score_geometry,
    summarize_geometry,
)
from oneshotscan.evaluation.geometry_regions import (
    add_mapping_regions,
    summarize_mapping_regions,
)
from oneshotscan.evaluation.visuals import (
    prediction_overlay,
    save_query_visualizations,
)
from oneshotscan.evaluation.photo_photometry import (
    score_photo_photometry,
    summarize_photo_photometry,
)
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets, save_scan


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_prediction(result, image, target_mask, annotation_xy, xyz, reference_fields):
    """Score geometry and gains after the scanner has consumed only RGB."""
    record, errors = score_geometry(result, image, target_mask, annotation_xy, xyz)
    restored = result["restoration"]
    corrected = result["illumination"]
    original = restored.result.image
    gain_replay = np.clip(original * corrected.gain, 0, 1)
    gain_replay[~corrected.valid] = original[~corrected.valid]
    gain_exact = bool(np.array_equal(gain_replay, corrected.image))

    if not gain_exact:
        raise AssertionError("Illumination-gain replay changed the corrected scan")

    record["illumination_gain_replay_exact"] = gain_exact

    if reference_fields is not None:
        photometry, _, _ = score_photo_photometry(
            original,
            corrected.image,
            restored.result.valid,
            restored.backward,
            reference_fields,
        )
        record["photometry"] = photometry

    return record, errors


def evaluate(
    manifest,
    output,
    *,
    model_directory=None,
    device="cpu",
    limit=None,
    grid_checkpoint=None,
    grid_backend="forward",
    boundary_checkpoint=None,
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
        "boundary": boundary_checkpoint,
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
    pooled_regions = {}

    for index in indices:
        entry = pages.entries[index]
        reference_fields = None
        receipt = None

        if native_rgb_root is None:
            image, target_mask, annotation_xy, reference_fields = pages.composition(
                index, return_reference=True
            )
        else:
            (
                image,
                target_mask,
                annotation_xy,
                reference_fields,
                receipt,
            ) = native_validation_composition(
                pages,
                index,
                native_rgb_root,
                isotropic_augmentation=True,
                return_reference=True,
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

            if len(records) < 8 or entry["id"] in requested_examples:
                example = output / "examples" / entry["id"]
                example.mkdir(parents=True)
                write_rgb(example / "input.png", image)
                write_json(example / "rejected.json", record)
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
                if "image_query_xy" in result["grid"]:
                    save_query_visualizations(example)
                else:
                    prediction_overlay(
                        image, result["boundary"]["contour_xy"], result["grid"]["xy"]
                    ).save(example / "regularized-grid.png")

        add_mapping_regions(
            record, pooled_regions, annotation_xy, pages.samples[index]["xyz"], errors
        )

        for name, values in errors.items():
            pooled[name].extend(values.tolist())

        records.append(record)
        write_json(output / "records.json", records)
        if len(records) % 10 == 0 or len(records) == len(indices):
            print(
                json.dumps(
                    {
                        "processed": len(records),
                        "captures": len(indices),
                        "latest_id": record["id"],
                        "latest_status": record["status"],
                    }
                ),
                flush=True,
            )

    accepted = [record for record in records if record["status"] == "ok"]
    report = {
        "protocol": protocol,
        **summarize_geometry(records, pooled),
        "mapping_regions": summarize_mapping_regions(records, pooled_regions),
        "photometry": summarize_photo_photometry(records),
        "complete_pipeline_ms_accepted": distribution(
            [item["timing_ms"]["complete_pipeline"] for item in accepted]
        ),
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
    parser.add_argument("--boundary-checkpoint", type=Path)
    parser.add_argument(
        "--grid-backend",
        choices=(
            "forward",
            "compact",
            "query",
            "reference",
            "recurrent",
            "unet",
            "unet-forward",
            "paper-attention",
            "fold-regions",
        ),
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
            {
                key: value
                for key, value in report.items()
                if key not in {"per_sample", "protocol"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
