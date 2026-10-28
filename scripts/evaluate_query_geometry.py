"""Evaluate the photo-only geometry stages before illumination is applied."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.capture_rgb import CaptureRGBPages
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
from oneshotscan.evaluation.visuals import (
    prediction_overlay,
    roi_overlay,
    save_query_visualizations,
)
from oneshotscan.evaluation.geometry_regions import (
    add_mapping_regions,
    summarize_mapping_regions,
)
from oneshotscan.evaluation.geometry_recovery import (
    GeometryEvaluationJournal,
    capture_identity,
)
from oneshotscan.pipeline.restoration import save_restoration
from oneshotscan.pipeline.scanner import GeometryScanner, ModelAssets


PROJECT = Path(__file__).resolve().parents[1]
FRAMES = ("capture-letterbox", "native-capture", "square-stress")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validation_pages(manifest, frame, native_rgb_root):
    if frame not in FRAMES:
        raise ValueError("Unknown geometry validation frame")

    if frame != "square-stress" and native_rgb_root is None:
        raise ValueError(
            "Capture-frame evaluation requires the original RGB root"
        )

    if frame == "capture-letterbox":
        return CaptureRGBPages(manifest, "validation", native_rgb_root)

    return RGBPages(manifest, "validation")


def evaluation_image(pages, index, frame, native_rgb_root):
    if frame == "native-capture":
        return native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )

    image, mask, xy = pages.composition(index)
    return image, mask, xy, {"frame": frame}


def save_geometry_example(destination, image, result, *, overwrite=False):
    has_samples = "image_query_xy" in result["grid"]

    if has_samples != ("predicted_paper_uv" in result["grid"]):
        raise ValueError(
            "Geometry examples require paired query and UV evidence"
        )

    destination.mkdir(parents=True, exist_ok=overwrite)
    write_rgb(destination / "input.png", image)
    save_restoration(destination / "scan", result["restoration"])
    prediction_overlay(
        image, result["boundary"]["contour_xy"], result["grid"]["xy"]
    ).save(destination / "predicted-grid.png")
    arrays = {
        "grid_xy": result["grid"]["xy"],
        "boundary_xy": result["boundary"]["contour_xy"],
        "shape_canonical": result["grid"]["shape_canonical"],
        "roi_heatmap_photo": result["roi"]["heatmap"],
        "roi_heatmap_scan": result["rectified_roi"],
    }

    for name in (
        "image_query_xy",
        "predicted_paper_uv",
        "source_xy_unit",
        "paper_lattice_uv",
    ):
        if name in result["grid"]:
            arrays[name] = result["grid"][name]

    np.savez_compressed(destination / "predictions.npz", **arrays)
    write_json(destination / "diagnostics.json", result["diagnostics"])

    if has_samples:
        save_query_visualizations(
            destination, sampling=result["grid"]["diagnostics"]
        )
    else:
        roi_overlay(image, result["roi"]["heatmap"]).save(
            destination / "roi-heatmap.png"
        )


def evaluate(
    manifest,
    output,
    *,
    frame="capture-letterbox",
    native_rgb_root=None,
    model_directory=None,
    grid_checkpoint=None,
    grid_backend="forward",
    boundary_checkpoint=None,
    aspect_checkpoint=None,
    roi_checkpoint=None,
    device="cpu",
    only_ids=(),
    save_ids=(),
    resume=False,
):
    manifest, output = map(Path, (manifest, output))

    if not resume and (output.exists() or output.is_symlink()):
        raise FileExistsError(
            "Geometry evaluation requires a fresh output directory"
        )

    pages = validation_pages(manifest, frame, native_rgb_root)
    available_ids = {entry["id"] for entry in pages.entries}

    if (set(only_ids) | set(save_ids)) - available_ids:
        raise ValueError(
            "Selected examples must belong to the validation split"
        )

    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if not only_ids or entry["id"] in set(only_ids)
    ]

    if not indices:
        raise ValueError("Geometry evaluation needs validation photographs")

    assets = (
        ModelAssets()
        if model_directory is None
        else ModelAssets.from_directory(model_directory)
    )
    overrides = {
        "grid": grid_checkpoint,
        "boundary": boundary_checkpoint,
        "aspect": aspect_checkpoint,
        "roi": roi_checkpoint,
    }
    assets = replace(
        assets,
        **{
            key: Path(path)
            for key, path in overrides.items()
            if path is not None
        },
    )
    scanner = GeometryScanner(assets, device=device, grid_backend=grid_backend)
    protocol = {
        "schema": "oneshotscan-photo-query-geometry-development-v1",
        "role": "development validation used for model comparison",
        "manifest_sha256": sha256(manifest),
        "input_contract": ["unmarked RGB photograph"],
        "composition_frame": frame,
        "grid_backend": grid_backend,
        "installation_assets": {
            name: str(path) for name, path in vars(assets).items()
        },
        "metric_grid_hw": list(METRIC_HW),
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y each scaled to a 320-pixel extent",
        "line_metric": "inverse annotated material lines; 1000-pixel output long edge",
        "official_uvdoc_line_metric": False,
        "model_sha256": scanner.hashes,
        "source_sha256": sha256(__file__),
        "pipeline_source_sha256": {
            str(path.relative_to(PROJECT)): sha256(path)
            for path in sorted((PROJECT / "src/oneshotscan").rglob("*.py"))
        },
        "selected_ids": [pages.entries[index]["id"] for index in indices],
        "complete_validation_split": len(indices) == len(pages),
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_used": False,
        "illumination_applied": False,
        "phone_latency_measured": False,
        "device": device,
        "saved_example_ids": sorted(set(save_ids)),
        "exact_capture_recovery": True,
    }
    journal = GeometryEvaluationJournal(output, protocol, resume=resume)
    pooled = {key: [] for key in rejected_errors(np.zeros((32, 32, 3)))}
    pooled_regions = {}
    records = []

    for position, index in enumerate(indices):
        entry = pages.entries[index]
        image, mask, xy, receipt = evaluation_image(
            pages, index, frame, native_rgb_root
        )
        record = {
            "id": entry["id"],
            "input_hw": list(image.shape[:2]),
            "composition": receipt,
        }

        identity = capture_identity(
            entry["id"], image, xy, pages.samples[index]["xyz"], receipt
        )
        recovered = journal.load(position, identity)

        if recovered is None:
            try:
                result = scanner.scan(image)
            except ValueError as error:
                record.update(
                    status="rejected",
                    reason=str(error),
                    relative_aspect_error=ASPECT_REJECTION_ERROR,
                )
                errors = rejected_errors(image)
            else:
                measured, errors = score_geometry(
                    result, image, mask, xy, pages.samples[index]["xyz"]
                )
                record.update(measured)
                diagnostics_name = (
                    "cloud"
                    if grid_backend == "forward"
                    else "coordinate_mapping"
                )
                record[diagnostics_name] = result["grid"].get("diagnostics", {})

                if entry["id"] in save_ids:
                    save_geometry_example(
                        output / "examples" / entry["id"],
                        image,
                        result,
                        overwrite=resume,
                    )
        else:
            record, errors = recovered

            if record["status"] == "ok" and entry["id"] in save_ids:
                example = output / "examples" / entry["id"]

                if not (example / "diagnostics.json").is_file():
                    raise ValueError(
                        "A committed example is missing; use fresh output"
                    )

        add_mapping_regions(
            record, pooled_regions, xy, pages.samples[index]["xyz"], errors
        )

        if recovered is None:
            journal.save(position, identity, record, errors)

        for key, values in errors.items():
            pooled[key].extend(values.tolist())

        records.append(record)
        write_json(output / "records.json", records)
        print(
            json.dumps(
                {
                    key: record[key]
                    for key in (
                        "id",
                        "status",
                        "reason",
                        "map_error_source_px",
                        "map_recall_3_source_px",
                    )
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
            [item["timing_ms"]["geometry_total"] for item in accepted]
        ),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame", choices=FRAMES, default="capture-letterbox")
    parser.add_argument("--native-rgb-root", type=Path)
    parser.add_argument("--model-directory", type=Path)
    parser.add_argument("--grid-checkpoint", type=Path)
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
            "rectified-residual",
            "local-correspondence",
            "line-field",
            "straight-field",
            "line-followup",
            "straight-followup",
            "differential",
        ),
        default="forward",
    )
    parser.add_argument("--boundary-checkpoint", type=Path)
    parser.add_argument("--aspect-checkpoint", type=Path)
    parser.add_argument("--roi-checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--only-id", action="append", default=[], dest="only_ids"
    )
    parser.add_argument(
        "--save-id", action="append", default=[], dest="save_ids"
    )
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
