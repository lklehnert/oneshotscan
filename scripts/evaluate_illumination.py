"""Post-hoc illumination regression with references loaded after inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from oneshotscan.data.io import read_manifest, read_rgb, write_json, write_rgb
from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_scan_file,
    srgb_to_linear,
)
from oneshotscan.lighting.illumination_model import load_lighting_checkpoint
from oneshotscan.pipeline.restoration import save_restoration
from oneshotscan.geometry.resample import resample
from oneshotscan.evaluation.text_evaluation import (
    ocr_engine_receipt,
    ocr_image,
    text_agreement,
)
from oneshotscan.markers.uv_evaluation import _cached_graph
from oneshotscan.markers.uv_pipeline import restore_uv_material


PROJECT = Path(__file__).resolve().parents[1]
METHODS = ("uncorrected", "classical", "unet")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compositing_reference(image, blank, valid, paper_white=0.97):
    """Cancel the author's encoded-RGB shading for a diagnostic reference."""
    if image.shape != blank.shape or valid.shape != image.shape[:2]:
        raise ValueError("Compositing reference needs registered RGB and HW validity")

    available = valid & (blank.min(axis=-1) > 0.08)
    available &= blank.max(axis=-1) < 0.995
    reference = np.clip(paper_white * image / np.maximum(blank, 1e-6), 0, 1)
    reference[~valid] = 1
    return reference.astype(np.float32), available


def pixel_metrics(image, reference, selected):
    difference = image.astype(float) - reference
    paper = selected & (reference.min(axis=-1) > 0.9)
    ink = selected & (reference.mean(axis=-1) < 0.7)
    pixels = int(selected.sum())
    luminance = image.mean(axis=-1)[paper]
    return {
        "pixels": pixels,
        "absolute_error_sum": float(np.abs(difference[selected]).sum()),
        "squared_error_sum": float((difference[selected] ** 2).sum()),
        "mae": float(np.abs(difference[selected]).mean()) if pixels else None,
        "rmse": float(np.sqrt((difference[selected] ** 2).mean())) if pixels else None,
        "ink_pixels": int(ink.sum()),
        "ink_absolute_error_sum": float(np.abs(difference[ink]).sum()),
        "paper_pixels": int(paper.sum()),
        "paper_absolute_error_sum": float(np.abs(difference[paper]).sum()),
        "paper_brightness_std": float(luminance.std()) if len(luminance) else None,
    }


def summarize(records, *, methods=METHODS):
    summary = {}

    for method in methods:
        measured = [
            record["methods"][method] for record in records if record["status"] == "ok"
        ]
        pixels = sum(item["pixels"] for item in measured)
        absolute = sum(item["absolute_error_sum"] for item in measured)
        squared = sum(item["squared_error_sum"] for item in measured)
        result = {
            "accepted_photometric_captures": len(measured),
            "pooled_mae": absolute / (3 * pixels) if pixels else None,
            "pooled_rmse": float(np.sqrt(squared / (3 * pixels))) if pixels else None,
            "scored_pixels": pixels,
        }

        for region in ("ink", "paper"):
            count = sum(item[region + "_pixels"] for item in measured)
            error = sum(item[region + "_absolute_error_sum"] for item in measured)
            result[region + "_mae"] = error / (3 * count) if count else None

        comparisons = [item["ocr"] for item in measured if "ocr" in item]

        if comparisons:
            characters = sum(item["reference_codepoints"] for item in comparisons)
            edits = sum(item["edit_distance"] for item in comparisons)
            result["ocr_reference_disagreement"] = {
                "captures": len(comparisons),
                "reference_codepoints": characters,
                "edit_distance": edits,
                "pooled_fraction": edits / characters if characters else None,
                "empty_reference_captures": sum(
                    not item["reference_codepoints"] for item in comparisons
                ),
                "scope": (
                    "accepted scans only; OCR reference outputs, "
                    "not human transcripts or official CER"
                ),
            }

        summary[method] = result

    return summary


def evaluate(
    manifest, raw, predictions, checkpoint, output, *, allow_regression=False, ocr=False
):
    if not allow_regression:
        raise ValueError(
            "Consumed benchmark scoring requires explicit regression opt-in"
        )

    if output.exists() or output.is_symlink():
        raise FileExistsError(
            "Illumination regression requires a fresh output directory"
        )

    entries = read_manifest(manifest)

    if len(entries) != 50 or any(
        entry["split"] != "test" or entry["source_dataset"] != "uvdoc-benchmark"
        for entry in entries
    ):
        raise ValueError("Expected the already-consumed 50-case UVDoc benchmark")

    model, metadata = load_lighting_checkpoint(checkpoint)

    if metadata.get("training_sources") != ["uvdoc-raw"]:
        raise ValueError("Expected the UVDoc-only development-selected lighting model")

    model_hash = sha256(checkpoint)
    output.mkdir(parents=True)
    source_files = [
        Path(__file__).resolve(),
        PROJECT / "src/oneshotscan/lighting/illumination.py",
        PROJECT / "src/oneshotscan/lighting/illumination_model.py",
        PROJECT / "src/oneshotscan/lighting/illumination_inference.py",
    ]
    engine = ocr_engine_receipt() if ocr else None
    protocol = {
        "schema": "flatscan-full-page-illumination-regression-v1",
        "role": "post-hoc regression on an already-consumed benchmark; no model selection",
        "manifest_sha256": sha256(manifest),
        "lighting_checkpoint_sha256": model_hash,
        "lighting_architecture": model.config.architecture,
        "model_selection": "126 development geometries with disjoint texture families",
        "training_manifest_sha256": metadata["manifest_sha256"],
        "source_sha256": {
            str(path.relative_to(PROJECT)): sha256(path) for path in source_files
        },
        "output_hw": [881, 601],
        "reference": "encoded RGB shading cancellation through the SAME predicted full-page map",
        "reference_limitation": (
            "oracle compositing diagnostic; absolute physical albedo and "
            "human transcripts are unavailable"
        ),
        "reference_source": (
            "https://github.com/tanguymagne/UVDoc-Dataset/blob/main/create_final.py"
        ),
        "reference_input_to_inference": False,
        "score_mask": "valid map and every blank-RGB channel strictly between .08 and .995",
        "geometry_rejections": "retained in 50-case capture counts; no cropped substitute",
        "ocr": engine,
    }
    write_json(output / "protocol.json", protocol)
    records = []

    for entry in entries:
        identifier = entry["id"]
        record = {"id": identifier}
        source_path = manifest.parent / "native/samples/rgb" / (identifier + ".png")
        marker_path = manifest.parent / "native/samples/uv" / (identifier + ".png")
        source, marker = read_rgb(source_path), read_rgb(marker_path)

        with np.load(predictions / (identifier + ".npz"), allow_pickle=False) as arrays:
            graph = _cached_graph(arrays, source.shape[:2])

        try:
            restored = restore_uv_material(
                source,
                graph,
                np.arange(4, 85, 10),
                np.arange(3, 58, 9),
                (881, 601),
                marker_hw=source.shape[:2],
                marker_image=marker,
            )
        except ValueError as error:
            record.update(status="geometry_rejected", reason=str(error))
            records.append(record)
            write_json(output / "records.json", records)
            continue

        directory = output / "examples" / identifier
        save_restoration(directory / "geometry", restored)
        input_path = directory / "geometry/restored.png"
        valid_path = directory / "geometry/valid.png"
        raw_bytes = input_path.read_bytes()
        record.update(
            source_sha256=sha256(source_path), raw_scan_sha256=sha256(input_path)
        )
        classical = normalize_scan_file(
            input_path, directory / "classical", valid_path=valid_path
        )
        learned = normalize_scan_file(
            input_path,
            directory / "unet",
            valid_path=valid_path,
            checkpoint_path=checkpoint,
        )
        images = {
            "uncorrected": read_rgb(input_path),
            "classical": read_rgb(directory / "classical/corrected.png"),
            "unet": read_rgb(directory / "unet/corrected.png"),
        }
        image_paths = {
            "uncorrected": input_path,
            "classical": directory / "classical/corrected.png",
            "unet": directory / "unet/corrected.png",
        }

        with np.load(directory / "unet/illumination.npz", allow_pickle=False) as fields:
            reproduced = linear_to_srgb(
                srgb_to_linear(images["uncorrected"]) * fields["gain_linear_rgb"]
            )
            unchanged = ~fields["valid"] | (fields["confidence"] == 0)
            reproduced[unchanged] = images["uncorrected"][unchanged]

        expected = np.rint(reproduced * 255).clip(0, 255).astype(np.uint8)

        with Image.open(image_paths["unet"]) as saved:
            exact = np.array_equal(expected, np.asarray(saved))

        if not exact or input_path.read_bytes() != raw_bytes:
            raise AssertionError(
                "Photometric output failed exact gain/source preservation"
            )

        # References are deliberately opened only after both methods finish.
        sample_metadata = json.loads(
            (raw / "metadata_sample" / (identifier + ".json")).read_text()
        )
        geometry = sample_metadata["geom_name"]

        if Path(geometry).name != geometry:
            raise ValueError("Expected a plain benchmark geometry identifier")

        blank_path = raw / "img_geom" / (geometry + ".png")
        blank = read_rgb(blank_path)

        if blank.shape != source.shape:
            raise ValueError("Reference blank and document need registered dimensions")

        sampled_blank = resample(blank, restored.backward).image
        reference, selected = compositing_reference(
            images["uncorrected"], sampled_blank, restored.result.valid
        )
        reference_path = directory / "encoded-reference.png"
        write_rgb(reference_path, reference)
        reference_ocr = ocr_image(reference_path, engine) if engine else None
        measured = {}

        for method, image in images.items():
            metrics = pixel_metrics(image, reference, selected)

            if engine:
                hypothesis = ocr_image(image_paths[method], engine)
                metrics["ocr"] = text_agreement(reference_ocr, hypothesis)

            measured[method] = metrics

        record.update(
            status="ok",
            methods=measured,
            scored_valid_fraction=float(
                selected.sum() / max(1, restored.result.valid.sum())
            ),
            reference_blank_sha256=sha256(blank_path),
            source_scan_unchanged=True,
            unet_gain_reproduction_byte_exact=exact,
            unet_checkpoint_sha256=learned["checkpoint_sha256"],
            classical_processing_ms=classical["processing_ms"],
            unet_processing_ms=learned["processing_ms"],
        )
        records.append(record)
        write_json(output / "records.json", records)
        print(
            json.dumps(
                {
                    "id": identifier,
                    "mae": {key: value["mae"] for key, value in measured.items()},
                }
            ),
            flush=True,
        )

    if sha256(checkpoint) != model_hash:
        raise AssertionError("Lighting model changed during regression")

    accepted = [record for record in records if record["status"] == "ok"]
    report = {
        "protocol": protocol,
        "captures": len(records),
        "accepted_full_page_scans": len(accepted),
        "rejected_full_page_scans": len(records) - len(accepted),
        "rejected_ids": [
            record["id"] for record in records if record["status"] != "ok"
        ],
        "exact_gain_reproduction_all": all(
            record["unet_gain_reproduction_byte_exact"] for record in accepted
        ),
        "raw_scans_unchanged_all": all(
            record["source_scan_unchanged"] for record in accepted
        ),
        "minimum_scored_valid_fraction": (
            min(record["scored_valid_fraction"] for record in accepted)
            if accepted
            else None
        ),
        "summary": summarize(records),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-regression", action="store_true")
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = evaluate(
        args.manifest,
        args.raw,
        args.predictions,
        args.checkpoint,
        args.output,
        allow_regression=args.allow_regression,
        ocr=args.ocr,
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "per_sample"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
