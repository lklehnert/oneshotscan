"""Render the selected lighting model and export the four-column README gallery."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination import normalize_scan_file


PROJECT = Path(__file__).resolve().parents[1]
EXAMPLE_IDS = ("00001", "00023", "00016", "00041")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_path(name):
    path = (PROJECT / name).resolve()

    if not path.is_relative_to(PROJECT):
        raise ValueError("Gallery assets must remain inside the project")

    return path


def export(selection_path, geometry, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a fresh gallery output directory")

    selection = json.loads(selection_path.read_text())
    checkpoint = project_path(selection["checkpoint"])

    if (
        selection["schema"] != "flatscan-lighting-final-selection-v4"
        or sha256(checkpoint) != selection["checkpoint_sha256"]
        or selection["ink_safety_gate"] != "pass"
    ):
        raise ValueError("Expected the completed development-selected paper model")

    for name, digest in selection["sources"].items():
        if sha256(project_path(name)) != digest:
            raise ValueError("Selected lighting inference source has changed")

    root = PROJECT / "docs/examples"
    provenance_path = root / "provenance.json"
    previous = json.loads(provenance_path.read_text())

    if previous["schema"] != "flatscan-readme-examples-v3":
        raise ValueError("Expected the existing three-column gallery")

    entries = {item["id"]: item for item in previous["examples"]}

    if set(entries) != set(EXAMPLE_IDS):
        raise ValueError("The gallery example IDs have changed")

    for identifier in EXAMPLE_IDS:
        directory = geometry / "examples" / identifier / "int8"

        if not all(
            (directory / name).is_file() for name in ("restored.png", "valid.png")
        ):
            raise FileNotFoundError(directory)

    output.mkdir(parents=True)
    write_json(output / "previous-provenance.json", previous)
    assets = []

    for identifier in EXAMPLE_IDS:
        item = entries[identifier]
        directory = geometry / "examples" / identifier / "int8"
        correction = output / identifier
        diagnostics = normalize_scan_file(
            directory / "restored.png",
            correction,
            valid_path=directory / "valid.png",
            checkpoint_path=checkpoint,
        )
        item["historical_illumination"] = item["illumination"]
        item["historical_unmasked_scan"] = dict(item["scan"])
        scan_name = identifier + "-scan.png"
        field_name = identifier + "-illumination.png"
        corrected_name = identifier + "-unet.png"
        files = {
            scan_name: directory / "restored.png",
            field_name: correction / "illumination.png",
            corrected_name: correction / "corrected.png",
        }

        for name, source in files.items():
            assets.append((root / name, source.read_bytes()))

        item["scan"].update(
            display_file=scan_name,
            display_sha256=sha256(directory / "restored.png"),
            source=str((directory / "restored.png").relative_to(PROJECT)),
            source_sha256=sha256(directory / "restored.png"),
            background_filter="undilated observed-paper-only resampling",
            source_mask_saved=True,
        )
        item["illumination_layer"] = {
            "display_file": field_name,
            "display_sha256": sha256(correction / "illumination.png"),
            "source": str((correction / "illumination.png").relative_to(PROJECT)),
            "array_source": str((correction / "illumination.npz").relative_to(PROJECT)),
            "array_sha256": sha256(correction / "illumination.npz"),
            "array_key": "illumination_field_rgb",
            "field_space": "encoded",
            "display": "direct RGB field; no contrast normalization or false color",
        }
        item["illumination"] = {
            "display_file": corrected_name,
            "display_sha256": sha256(correction / "corrected.png"),
            "source": str((correction / "corrected.png").relative_to(PROJECT)),
            "backend": diagnostics["backend"],
            "checkpoint_sha256": selection["checkpoint_sha256"],
            "geometry_or_sampling_changed": False,
            "native_field_resolution_hw": diagnostics["field_resolution_hw"],
            "source_rescaled": diagnostics["source_rescaled"],
            "selected_paper_fraction": diagnostics["selected_paper_fraction"],
            "measurement": "illustration only; no new benchmark scoring",
        }
        canvas = Image.new("RGB", (1280, 505), "white")
        draw = ImageDraw.Draw(canvas)
        paths = (
            root / item["feature_input"]["display_file"],
            directory / "restored.png",
            correction / "illumination.png",
            correction / "corrected.png",
        )
        labels = (
            "Original + detected features",
            "Full-page rectification",
            "Raw illumination field",
            "Paper-aware U-Net output",
        )

        for column, (path, label) in enumerate(zip(paths, labels, strict=True)):
            with Image.open(path) as image:
                thumbnail = image.convert("RGB")
                thumbnail.thumbnail((310, 460), Image.Resampling.LANCZOS)

            canvas.paste(thumbnail, (column * 320 + 5, 35))
            draw.text((column * 320 + 5, 10), label, fill="black")

        canvas.save(output / (identifier + "-four-columns.jpg"), quality=90)

    for path, contents in assets:
        path.write_bytes(contents)

    previous.update(
        schema="flatscan-readme-examples-v4",
        scope="feature overlay, full-page rectification, raw lighting field and corrected scan",
        change_scope="paper-aware lighting selection and paper-only border sampling",
        illumination_selection=str(selection_path.relative_to(PROJECT)),
        illumination_selection_sha256=sha256(selection_path),
        illumination_checkpoint_sha256=selection["checkpoint_sha256"],
        geometry_regression=str(geometry.relative_to(PROJECT)),
        additional_benchmark_scoring=False,
    )
    write_json(provenance_path, previous)
    write_json(output / "gallery.json", previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(args.selection.resolve(), args.geometry.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
