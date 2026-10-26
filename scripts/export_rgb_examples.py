"""Export four-column examples from a completed ordinary-RGB evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

from oneshotscan.data.io import write_json


EXAMPLE_IDS = ("08_00000_1", "08_00002_1", "08_00005_1", "08_00007_1")
DISPLAY_FILES = {
    "input": "predicted-grid.png",
    "scan": "restored.png",
    "illumination": "photometric/illumination.png",
    "corrected": "photometric/corrected.png",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(evaluation, destination, *, identifiers=EXAMPLE_IDS):
    evaluation, destination = Path(evaluation), Path(destination)

    if destination.exists() or destination.is_symlink():
        raise FileExistsError("RGB example export requires a fresh destination")

    report_path = evaluation / "report.json"
    report = json.loads(report_path.read_text())
    protocol = report["protocol"]

    if (
        protocol.get("schema") != "oneshotscan-rgb-five-stage-validation-v1"
        or protocol.get("ground_truth_in_scanner_inputs") is not False
        or protocol.get("input_contract")
        != ["unmarked RGB photograph", "photo-pixel pinhole intrinsics"]
    ):
        raise ValueError("Examples require the measured five-stage RGB contract")

    records = {record["id"]: record for record in report["per_sample"]}

    if isinstance(identifiers, (str, bytes)):
        raise ValueError("Example identifiers must be a sequence of plain capture IDs")

    identifiers = tuple(identifiers)

    if (
        not identifiers
        or any(
            not isinstance(identifier, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", identifier) is None
            for identifier in identifiers
        )
        or len(set(identifiers)) != len(identifiers)
    ):
        raise ValueError("Example identifiers must be nonempty, plain and unique")

    if any(identifier not in records for identifier in identifiers):
        raise ValueError("Every requested example must belong to the measured report")

    pending = []

    for identifier in identifiers:
        record = records[identifier]

        if (
            record.get("status") != "ok"
            or not record["source_pixel_replay_exact"]
            or not record["illumination_gain_replay_exact"]
        ):
            raise ValueError("Each example must preserve source-pixel and gain replay")

        directory = evaluation / "examples" / identifier
        files = {}

        for name, relative in DISPLAY_FILES.items():
            path = directory / relative

            with Image.open(path) as image:
                image.verify()

            files[name] = path

        pending.append((identifier, record, directory, files))

    destination.mkdir(parents=True)
    examples = []

    for identifier, record, directory, files in pending:
        displays = {}

        for name, source in files.items():
            filename = f"{identifier}-{name}.png"
            target = destination / filename
            target.write_bytes(source.read_bytes())

            with Image.open(target) as image:
                size = list(image.size)

            displays[name] = {
                "file": filename,
                "sha256": sha256(target),
                "size_wh": size,
                "copied_byte_for_byte": True,
            }

        examples.append(
            {
                "id": identifier,
                "displays": displays,
                "raw_input_sha256": sha256(directory / "input.png"),
                "intrinsics_sha256": sha256(directory / "intrinsics.json"),
                "relative_aspect_error": record["relative_aspect_error"],
                "map_error_source_px": record["map_error_source_px"],
                "material_lines": record.get("material_lines"),
                "native_composition": record.get("native_composition"),
                "source_pixel_replay_exact": record["source_pixel_replay_exact"],
                "gain_replay_exact": record["illumination_gain_replay_exact"],
            }
        )

    provenance = {
        "schema": "oneshotscan-readme-rgb-examples-v1",
        "role": "development examples from UVDoc RGB compositions",
        "native_rgb_composition": protocol.get("native_rgb_composition", False),
        "metric_frame": protocol.get("metric_frame"),
        "inference_inputs": protocol["input_contract"],
        "input_overlay": "predicted grid and boundary added after inference for display",
        "raw_illumination_layer": "saved encoded-RGB illumination field; no heatmap coloring",
        "source_report_sha256": sha256(report_path),
        "model_sha256": protocol["model_sha256"],
        "mobile_latency_measured": False,
        "examples": examples,
    }
    write_json(destination / "provenance.json", provenance)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument(
        "--id",
        action="append",
        dest="identifiers",
        help="Select a measured capture; repeat for good and difficult examples",
    )
    arguments = parser.parse_args()
    export(
        arguments.evaluation,
        arguments.destination,
        identifiers=(
            EXAMPLE_IDS if arguments.identifiers is None else arguments.identifiers
        ),
    )


if __name__ == "__main__":
    main()
