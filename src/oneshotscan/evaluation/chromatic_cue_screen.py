"""Full-native RGB-only color observations; this module is not a scanner."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.io import write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.geometry.chromatic_illumination import measure_chromatic_cue


EXAMPLE_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")


def _write_json(path, payload):
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def screen(manifest, native_rgb_root, output):
    manifest, output = Path(manifest), Path(output)
    pages = RGBPages(manifest, "validation", seed=29)

    if len(pages.entries) != 126:
        raise ValueError("The fixed screen requires all 126 development captures")

    if output.exists():
        raise FileExistsError("A new output directory is required")

    output.mkdir(parents=True)
    records = []
    started = time.perf_counter()

    for index, entry in enumerate(pages.entries):
        photo, _, _, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        identifier = entry["id"]
        record = {
            "id": identifier,
            "input_hw": list(photo.shape[:2]),
            "input_rgb_float_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
            "composition": composition,
        }
        capture_started = time.perf_counter()

        try:
            measured = measure_chromatic_cue(photo)
        except ValueError as error:
            record.update(status="rgb_selection_failed", reason=str(error))
        else:
            locations = np.array(measured.pop("source_xy"), dtype=float).reshape(-1, 2)
            colors = np.array(measured.pop("encoded_rgb"), dtype=float).reshape(-1, 3)
            observations = output / f"{identifier}-observations.npz"
            np.savez_compressed(observations, source_xy=locations, encoded_rgb=colors)
            record.update(measured)
            record["observations"] = {
                "path": observations.name,
                "sha256": file_hash(observations),
            }

            if identifier in EXAMPLE_IDS:
                overlay = photo.copy()

                for x, y in np.rint(locations).astype(int):
                    cv2.circle(overlay, (int(x), int(y)), 3, (0.05, 0.9, 0.15), 1)

                write_rgb(output / f"{identifier}-input.png", photo)
                write_rgb(output / f"{identifier}-selected-colors.png", overlay)

        record["wall_seconds"] = time.perf_counter() - capture_started
        records.append(record)
        _write_json(output / f"{identifier}-record.json", record)
        print(json.dumps({"id": identifier, "status": record["status"]}), flush=True)

    measured = [record for record in records if record["status"] == "measured"]
    summary = {
        "captures": len(records),
        "measured_captures": len(measured),
        "insufficient_patch_captures": sum(
            record["status"] == "insufficient_patches" for record in records
        ),
        "rgb_selection_failed_captures": sum(
            record["status"] == "rgb_selection_failed" for record in records
        ),
        "wall_seconds": time.perf_counter() - started,
    }

    for encoding in ("encoded_rank", "linear_rank"):
        if measured:
            ratios = np.array(
                [record[encoding]["relative_singular_values"] for record in measured]
            )
            residuals = np.array(
                [
                    record[encoding]["best_affine_rank_one_residual_rms_per_channel"]
                    for record in measured
                ]
            )
            summary[encoding] = {
                "median_relative_singular_values": np.median(ratios, axis=0).tolist(),
                "p95_relative_singular_values": np.quantile(
                    ratios, 0.95, axis=0
                ).tolist(),
                "median_rank_one_residual_rms": float(np.median(residuals)),
                "p95_rank_one_residual_rms": float(np.quantile(residuals, 0.95)),
            }

    report = {
        "schema": "oneshotscan-chromatic-illumination-screen-v1",
        "scope": "RGB-selected color variation on the fixed full native protocol",
        "qualifies_scanner_accuracy": False,
        "inference_inputs": ["ordinary composed RGB photograph"],
        "geometry_annotation_role": "native composition synthesis only",
        "manifest": str(manifest.resolve()),
        "manifest_sha256": file_hash(manifest),
        "source_hashes": {
            str(path.relative_to(Path(__file__).resolve().parents[1])): file_hash(path)
            for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
        },
        "summary": summary,
        "records": records,
        "limitations": [
            "Color rank does not identify directional lights or recover normals.",
            "Printed color and camera processing can create chromatic variation.",
            "The sRGB inverse transfer is an assumption, not a camera calibration.",
            "No geometry prediction or scanner accuracy measurement is made.",
        ],
    }
    _write_json(output / "report.json", report)
    print("SUMMARY", json.dumps(summary), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    arguments = vars(parser.parse_args())
    screen(**arguments)


if __name__ == "__main__":
    main()
