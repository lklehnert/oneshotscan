"""Higher-resolution UVDoc-only lighting references for shadow experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.marker_graph import uv_paper_mask
from oneshotscan.geometry.resample import bilinear_samples


OUTPUT_HW = (640, 448)
DATA_SCHEMA = "flatscan-uvdoc-illumination-data-v1"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rectify_reference(image, paper, grid, output_hw=OUTPUT_HW):
    """Sample reference lighting using annotations during data preparation only."""
    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or paper.shape != image.shape[:2]
        or grid.shape != (89, 61, 2)
        or not np.isfinite(grid).all()
        or len(output_hw) != 2
        or min(output_hw) < 8
    ):
        raise ValueError("Lighting preparation needs RGB, a mask and 89x61 geometry")

    rows, columns = np.meshgrid(
        np.linspace(0, 88, output_hw[0]),
        np.linspace(0, 60, output_hw[1]),
        indexing="ij",
    )
    query = np.stack((columns, rows), axis=-1)
    mapping, _ = bilinear_samples(grid, query)
    warped, inside = bilinear_samples(image, mapping)
    support, _ = bilinear_samples(paper.astype(float), mapping)
    valid = inside & (support > 0.99)
    return warped, valid


def prepare(parent_manifest, raw, annotations, output, *, output_hw=OUTPUT_HW):
    """Reuse the fixed development split and textures without network access."""
    if len(output_hw) != 2 or any(
        not isinstance(size, int) or size < 8 or size % 8 for size in output_hw
    ):
        raise ValueError("Reference dimensions must be positive multiples of eight")

    parent_manifest = Path(parent_manifest)
    raw, annotations, output = Path(raw), Path(annotations), Path(output)
    parent = json.loads(parent_manifest.read_text())
    parent_protocol = parent_manifest.parent / "protocol.json"

    if (
        parent.get("schema") != DATA_SCHEMA
        or parent.get("source_dataset") != "uvdoc-raw"
        or file_sha256(parent_protocol) != parent.get("protocol_sha256")
    ):
        raise ValueError(
            "Expected the hash-checked UVDoc lighting development manifest"
        )

    if output.exists() or output.is_symlink():
        raise FileExistsError("Higher-resolution lighting data needs a fresh directory")

    geometry_splits = {}
    texture_splits = {}

    for item in parent["samples"]:
        if (
            item.get("source_dataset") != "uvdoc-raw"
            or item["split"] not in {"train", "validation"}
            or not re.fullmatch(r"(?:0[0-8]|10)_\d{5}_1", item["id"])
            or item["session"]
            not in (
                {"00", "01", "02", "03", "04", "05", "06", "07"}
                if item["split"] == "train"
                else {"08", "10"}
            )
        ):
            raise ValueError("Only the frozen UVDoc development split is allowed")

        previous = geometry_splits.setdefault(item["geometry_id"], item["split"])

        if previous != item["split"]:
            raise ValueError("Lighting geometry leakage across splits")

    for item in parent["textures"]:
        family = item["family"]
        source = (parent_manifest.parent / item["path"]).resolve()

        if (
            item["split"] not in {"train", "validation"}
            or not family.isdigit()
            or not 6 <= int(family) <= 59
            or not source.is_relative_to(parent_manifest.parent.resolve())
            or file_sha256(source) != item["sha256"]
        ):
            raise ValueError("Texture source differs from UVDoc-only development data")

        previous = texture_splits.setdefault(family, item["split"])

        if previous != item["split"]:
            raise ValueError("Lighting texture family leakage across splits")

    protocol = {
        "schema": DATA_SCHEMA,
        "source_dataset": "uvdoc-raw",
        "training_sources": ["uvdoc-raw"],
        "parent_manifest_sha256": file_sha256(parent_manifest),
        "parent_protocol_sha256": file_sha256(parent_protocol),
        "output_hw": list(output_hw),
        "geometry_split": "unchanged sessions 00..07 train; 08/10 validation",
        "texture_split": "unchanged whole-family split; benchmark sources excluded",
        "annotation_role": "reference preparation only; no annotation input to inference",
    }
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)
    textures = []

    for item in parent["textures"]:
        source = parent_manifest.parent / item["path"]
        relative = Path("textures") / source.name
        destination = output / relative
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(source.read_bytes())
        textures.append({**item, "path": relative.as_posix()})

    records = []

    for item in parent["samples"]:
        identifier = item["id"]
        source = raw / "samples/rgb" / (identifier + ".png")
        marker = raw / "samples/uv" / (identifier + ".png")
        annotation = annotations / (identifier + ".npz")

        if (
            file_sha256(source) != item["source_rgb_sha256"]
            or file_sha256(marker) != item["marker_sha256"]
            or file_sha256(annotation) != item["annotation_sha256"]
        ):
            raise ValueError(f"Original lighting reference changed: {identifier}")

        image = read_rgb(source)
        paper = uv_paper_mask(read_rgb(marker))

        with np.load(annotation, allow_pickle=False) as arrays:
            grid = resize_points(arrays["xy"], (512, 512), image.shape[:2])

        warped, valid = rectify_reference(image, paper, grid, output_hw)
        relative = Path("shading") / (identifier + ".png")
        validity = Path("valid") / (identifier + ".png")
        write_rgb(output / relative, warped)
        (output / validity).parent.mkdir(exist_ok=True)
        Image.fromarray(valid.astype(np.uint8) * 255).save(output / validity)
        records.append(
            {
                **item,
                "shading_path": relative.as_posix(),
                "valid_path": validity.as_posix(),
                "shading_sha256": file_sha256(output / relative),
                "valid_sha256": file_sha256(output / validity),
                "valid_fraction": float(valid.mean()),
            }
        )

        if len(records) % 50 == 0:
            print(json.dumps({"prepared": len(records)}), flush=True)

    result = {
        **parent,
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "output_hw": list(output_hw),
        "samples": records,
        "textures": textures,
        "source_sha256": file_sha256(__file__),
    }
    write_json(output / "manifest.json", result)
    return {"samples": len(records), "textures": len(textures), "output_hw": output_hw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--height", type=int, default=OUTPUT_HW[0])
    parser.add_argument("--width", type=int, default=OUTPUT_HW[1])
    arguments = parser.parse_args()
    print(
        json.dumps(
            prepare(
                arguments.parent_manifest,
                arguments.raw,
                arguments.annotations,
                arguments.output,
                output_hw=(arguments.height, arguments.width),
            )
        )
    )


if __name__ == "__main__":
    main()
