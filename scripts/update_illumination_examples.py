"""Export the documented feature-overlay / geometry / U-Net example triptychs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from oneshotscan.markers.coded_reference import detect_coded_references
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.grid import resize_points


PROJECT = Path(__file__).resolve().parents[1]
EXAMPLE_IDS = ("00001", "00023", "00016", "00041")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_overlay(source, marker, detected_xy):
    """Visualize inference detections from the separate rendered marker channel."""
    preview = Image.fromarray(np.rint(source * 255).astype(np.uint8))
    preview.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    points = resize_points(detected_xy, (512, 512), preview.size[::-1])
    draw = ImageDraw.Draw(preview)

    for x, y in points:
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255, 0, 190))

    references = detect_coded_references(marker)

    for anchor in references:
        corners = resize_points(anchor.corners_xy, marker.shape[:2], preview.size[::-1])
        draw.line(
            [tuple(corner) for corner in corners] + [tuple(corners[0])],
            fill=(255, 0, 190),
            width=2,
        )

    return preview, len(points), [anchor.identifier for anchor in references]


def export(regression, checkpoint):
    root = PROJECT / "docs/examples"
    provenance_path = root / "provenance.json"
    previous = json.loads(provenance_path.read_text())

    if previous.get("schema") != "flatscan-readme-examples-v2":
        raise ValueError("Expected the full-page gallery before its U-Net extension")

    report = json.loads((regression / "report.json").read_text())
    checkpoint_hash = sha256(checkpoint)

    if report["protocol"]["lighting_checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(
            "The evaluated U-Net checkpoint differs from the requested model"
        )

    records = {record["id"]: record for record in report["per_sample"]}
    original_hashes = {
        item["id"]: (
            sha256(root / item["original"]["display_file"]),
            sha256(root / item["scan"]["display_file"]),
        )
        for item in previous["examples"]
    }
    preview_root = PROJECT / "artifacts/illumination-validation/previews"
    preview_root.mkdir(parents=True, exist_ok=True)
    write_json(preview_root / "provenance-before-illumination.json", previous)

    for item in previous["examples"]:
        identifier = item["id"]

        if identifier not in EXAMPLE_IDS or records[identifier]["status"] != "ok":
            raise ValueError(
                "Each documented example needs a successful measured output"
            )

        bundle = regression / "examples" / identifier
        raw_scan = bundle / "geometry/restored.png"
        corrected = bundle / "unet/corrected.png"
        source_path = PROJECT / item["original"]["source"]
        marker_path = (
            PROJECT
            / "data/uvdoc-benchmark-derived-v2/native/samples/uv"
            / (identifier + ".png")
        )
        cache = (
            PROJECT
            / "artifacts/uvdoc-research-freeze-v2/heldout-detection-int8"
            / (identifier + ".npz")
        )

        if raw_scan.read_bytes() != (root / item["scan"]["display_file"]).read_bytes():
            raise ValueError(
                "The postprocessing regression changed a documented raw scan"
            )

        with np.load(cache, allow_pickle=False) as arrays:
            points = arrays["detected_xy"]

        overlay, count, codes = feature_overlay(
            read_rgb(source_path), read_rgb(marker_path), points
        )
        overlay_name = identifier + "-features.png"
        corrected_name = identifier + "-unet.png"
        overlay.save(root / overlay_name)
        (root / corrected_name).write_bytes(corrected.read_bytes())
        item["feature_input"] = {
            "display_file": overlay_name,
            "display_sha256": sha256(root / overlay_name),
            "display_size_wh": list(overlay.size),
            "description": (
                "Original RGB thumbnail plus magenta inference-detection "
                "overlay from the separately rendered marker exposure"
            ),
            "source_rgb_sha256": sha256(source_path),
            "marker_channel_source": str(marker_path.relative_to(PROJECT)),
            "marker_channel_sha256": sha256(marker_path),
            "detections_source": str(cache.relative_to(PROJECT)),
            "detections_sha256": sha256(cache),
            "detected_feature_points": count,
            "decoded_reference_ids": codes,
            "raw_physical_projector_photograph": False,
            "visualization_only": True,
        }
        item["illumination"] = {
            "display_file": corrected_name,
            "display_sha256": sha256(root / corrected_name),
            "source": str(corrected.relative_to(PROJECT)),
            "copied_byte_for_byte": True,
            "output_hw": report["protocol"]["output_hw"],
            "backend": "trained residual-envelope U-Net plus observed-paper prior",
            "checkpoint_sha256": checkpoint_hash,
            "measurement": records[identifier]["methods"]["unet"],
            "comparison_raw": records[identifier]["methods"]["uncorrected"],
            "gain_reproduction_byte_exact": records[identifier][
                "unet_gain_reproduction_byte_exact"
            ],
            "geometry_or_sampling_changed": False,
        }

        canvas = Image.new("RGB", (900, 475), "white")
        draw = ImageDraw.Draw(canvas)
        sources = (overlay, Image.open(raw_scan), Image.open(corrected))
        labels = (
            "Original + detected feature overlay",
            "Full-page geometric rectification",
            "U-Net illumination correction",
        )

        for column, (image, label) in enumerate(zip(sources, labels, strict=True)):
            resized = image.convert("RGB")
            resized.thumbnail((290, 440), Image.Resampling.LANCZOS)
            canvas.paste(resized, (column * 300 + 5, 30))
            draw.text((column * 300 + 5, 8), label, fill="black")

        canvas.save(preview_root / (identifier + "-triptych.jpg"), quality=90)

    for item in previous["examples"]:
        identifier = item["id"]
        current = (
            sha256(root / item["original"]["display_file"]),
            sha256(root / item["scan"]["display_file"]),
        )

        if current != original_hashes[identifier]:
            raise AssertionError(
                "Original previews and raw full-page scans must remain unchanged"
            )

    previous.update(
        schema="flatscan-readme-examples-v3",
        scope=(
            "feature-visible input visualization, complete-page source-pixel "
            "rectification, separate trained U-Net illumination-field correction"
        ),
        model_or_training_changes=True,
        change_scope="lighting U-Net added; geometric detector and full-page mapper unchanged",
        illumination_report=str((regression / "report.json").relative_to(PROJECT)),
        illumination_report_sha256=sha256(regression / "report.json"),
        illumination_checkpoint_sha256=checkpoint_hash,
    )
    write_json(provenance_path, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    arguments = parser.parse_args()
    export(arguments.regression.resolve(), arguments.checkpoint.resolve())


if __name__ == "__main__":
    main()
