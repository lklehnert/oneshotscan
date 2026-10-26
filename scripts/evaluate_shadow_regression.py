"""Score a development-selected lighting model on consumed full-page regressions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from oneshotscan.evaluation.composition_photometry import (
    compositing_reference,
    pixel_metrics,
    summarize,
)
from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_scan_file,
    srgb_to_linear,
)
from oneshotscan.geometry.resample import resample
from oneshotscan.evaluation.text_evaluation import (
    ocr_engine_receipt,
    ocr_image,
    text_agreement,
)


METHODS = ("uncorrected", "classical", "previous_unet", "selected_unet")
PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reproduce_gain(source, bundle):
    with np.load(bundle / "illumination.npz", allow_pickle=False) as fields:
        if "field_space" in fields:
            encoded = str(fields["field_space"]) == "encoded"
            values = source if encoded else srgb_to_linear(source)
            corrected = values * fields["gain_rgb"]
            corrected = (
                np.clip(corrected, 0, 1) if encoded else linear_to_srgb(corrected)
            )
            corrected[~fields["valid"]] = source[~fields["valid"]]
        else:
            corrected = linear_to_srgb(
                srgb_to_linear(source) * fields["gain_linear_rgb"]
            )
            unchanged = ~fields["valid"] | (fields["confidence"] == 0)
            corrected[unchanged] = source[unchanged]

    expected = np.rint(corrected * 255).clip(0, 255).astype(np.uint8)
    return np.array_equal(expected, np.asarray(Image.open(bundle / "corrected.png")))


def evaluate(
    geometry, raw, selection, previous, output, *, allow_regression=False, ocr=False
):
    if not allow_regression:
        raise ValueError(
            "Consumed benchmark scoring requires explicit regression opt-in"
        )

    if output.exists() or output.is_symlink():
        raise FileExistsError("Lighting comparison needs a fresh output directory")

    frozen = json.loads(selection.read_text())
    checkpoint = Path(frozen["checkpoint"])

    if sha256(checkpoint) != frozen["checkpoint_sha256"]:
        raise ValueError("The development-selected checkpoint changed")

    for name, expected in frozen["sources"].items():
        if sha256(name) != expected:
            raise ValueError("Selected model or inference source changed")

    geometric = json.loads((geometry / "report.json").read_text())
    records = [item for item in geometric["per_capture"] if item["runtime"] == "int8"]

    if len(records) != 50 or geometric["evaluation_role"].startswith("development"):
        raise ValueError("Expected the consumed 50-case complete-page regression")

    engine = ocr_engine_receipt() if ocr else None
    protocol = {
        "schema": "flatscan-shadow-posthoc-regression-v2",
        "role": "post-hoc consumed-benchmark regression; no model or parameter selection",
        "selection_sha256": sha256(selection),
        "lighting_checkpoint_sha256": sha256(checkpoint),
        "previous_checkpoint_sha256": sha256(previous),
        "geometry_report_sha256": sha256(geometry / "report.json"),
        "output_hw": [881, 601],
        "reference": "encoded RGB shading cancellation through the same paper-supported map",
        "reference_limitation": "compositing diagnostic; physical albedo and human transcripts unavailable",
        "reference_input_to_inference": False,
        "ocr": engine,
        "source_sha256": sha256(__file__),
    }
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    measured_records = []

    for record in records:
        identifier = record["id"]

        if record["status"] != "ok":
            measured_records.append(
                {
                    "id": identifier,
                    "status": "geometry_rejected",
                    "reason": record["reason"],
                }
            )
            continue

        directory = output / "examples" / identifier
        geometry_directory = geometry / "examples" / identifier / "int8"
        scan_path = geometry_directory / "restored.png"
        valid_path = geometry_directory / "valid.png"
        source_hash = sha256(scan_path)
        scans = {"uncorrected": read_rgb(scan_path)}
        paths = {"uncorrected": scan_path}
        timings = {}

        for method, model in (
            ("classical", None),
            ("previous_unet", previous),
            ("selected_unet", checkpoint),
        ):
            report = normalize_scan_file(
                scan_path,
                directory / method,
                valid_path=valid_path,
                checkpoint_path=model,
            )
            paths[method] = directory / method / "corrected.png"
            scans[method] = read_rgb(paths[method])
            timings[method] = report.get("processing_ms", report.get("total_ms"))

            if not reproduce_gain(scans["uncorrected"], directory / method):
                raise AssertionError(
                    "Saved correction does not reproduce from its gains"
                )

        if sha256(scan_path) != source_hash:
            raise AssertionError("Lighting inference modified the raw geometric scan")

        # Open reference-only material after every inference method has finished.
        metadata = json.loads(
            (raw / "metadata_sample" / (identifier + ".json")).read_text()
        )
        name = metadata["geom_name"]

        if Path(name).name != name:
            raise ValueError("Expected a plain reference geometry identifier")

        with np.load(
            geometry_directory / "backward-map.npz", allow_pickle=False
        ) as arrays:
            backward = BackwardMap(
                arrays["xy"],
                arrays["valid"],
                arrays["support"],
                {},
                arrays["source_mask"],
            )

        blank_path = raw / "img_geom" / (name + ".png")
        blank = resample(read_rgb(blank_path), backward).image
        reference, selected = compositing_reference(
            scans["uncorrected"], blank, backward.valid
        )
        reference_path = directory / "reference.png"
        write_rgb(reference_path, reference)
        reference_text = ocr_image(reference_path, engine) if engine else None
        methods = {}

        for method in METHODS:
            metrics = pixel_metrics(scans[method], reference, selected)

            if engine:
                metrics["ocr"] = text_agreement(
                    reference_text, ocr_image(paths[method], engine)
                )

            methods[method] = metrics

        measured_records.append(
            {
                "id": identifier,
                "status": "ok",
                "methods": methods,
                "raw_scan_sha256": source_hash,
                "raw_scan_path": str(scan_path),
                "reference_blank_sha256": sha256(blank_path),
                "processing_ms": timings,
                "gain_reproduction_byte_exact": True,
                "raw_scan_unchanged": True,
            }
        )
        write_json(output / "records.json", measured_records)
        print(
            json.dumps(
                {
                    "id": identifier,
                    "mae": {method: item["mae"] for method, item in methods.items()},
                }
            ),
            flush=True,
        )

    report = {
        "protocol": protocol,
        "captures": len(measured_records),
        "accepted_full_page_scans": sum(
            item["status"] == "ok" for item in measured_records
        ),
        "rejected_ids": [
            item["id"] for item in measured_records if item["status"] != "ok"
        ],
        "summary": summarize(measured_records, methods=METHODS),
        "per_sample": measured_records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-regression", action="store_true")
    parser.add_argument("--ocr", action="store_true")
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    report = evaluate(
        arguments.geometry,
        arguments.raw,
        arguments.selection,
        arguments.previous,
        arguments.output,
        allow_regression=arguments.allow_regression,
        ocr=arguments.ocr,
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
