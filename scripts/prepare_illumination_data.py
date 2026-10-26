"""Prepare UVDoc-only, disjoint texture and lighting data for field prediction."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import zipfile
import zlib

import numpy as np

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.marker_graph import uv_paper_mask
from oneshotscan.data.remote_zip import RangeReader, read_member
from oneshotscan.geometry.resample import bilinear_samples


SCHEMA = "flatscan-uvdoc-illumination-data-v1"
OUTPUT_HW = (320, 224)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def texture_selection(index):
    """Select numeric source families 06..59; entire families stay disjoint.

    Benchmark sources 01..05 and all nonnumeric benchmark book/magazine names
    are excluded. The raw archive's similarly named 04/05 families are also
    excluded conservatively. Selection uses filenames only, never image scores.
    """
    families = defaultdict(list)

    for item in index["members"]:
        match = re.fullmatch(r"UVDoc_raw/textures/(\d{2})-[^/]+\.png", item["name"])

        if match and 6 <= int(match[1]) <= 59:
            if not 0 < item["bytes"] <= 32 * 1024**2:
                raise ValueError("Oversized UVDoc texture")

            families[match[1]].append(item)

    selected = []

    for family, items in sorted(families.items()):
        items = sorted(items, key=lambda item: item["name"])
        indices = np.linspace(0, len(items) - 1, min(3, len(items)), dtype=int)
        split = "validation" if int(family) % 5 == 0 else "train"

        for index in indices:
            selected.append({**items[index], "family": family, "split": split})

    if not selected:
        raise ValueError("No eligible UVDoc texture families")

    return selected


def create_plan(index_path, session_path, output):
    output = Path(output)
    destination = output / "protocol.json"

    if destination.exists():
        raise FileExistsError("Illumination protocol is already frozen")

    index = json.loads(Path(index_path).read_text())
    sessions = json.loads(Path(session_path).read_text())
    geometries = [
        item for item in sessions["samples"] if item["split"] in {"train", "validation"}
    ]
    counts = {
        split: sum(item["split"] == split for item in geometries)
        for split in ("train", "validation")
    }

    if counts != {"train": 774, "validation": 126}:
        raise ValueError("Expected the frozen UVDoc development geometries")

    textures = texture_selection(index)
    protocol = {
        "schema": SCHEMA,
        "source_dataset": "uvdoc-raw",
        "archive_index_sha256": sha256(index_path),
        "session_protocol_sha256": sha256(session_path),
        "archive": index["receipt"],
        "textures": textures,
        "geometries": geometries,
        "output_hw": list(OUTPUT_HW),
        "training_sources": ["uvdoc-raw"],
        "geometry_counts": counts,
        "texture_counts": {
            split: sum(item["split"] == split for item in textures) for split in counts
        },
        "texture_split": "whole numeric source families; multiples of five are validation",
        "benchmark_exclusion": "numeric families 01..05 and all nonnumeric names excluded",
        "derivation": (
            "captured blank RGB lighting and original UVDoc document textures; "
            "no external image sources"
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(destination, protocol)
    return protocol


def load_protocol(output):
    protocol = json.loads((Path(output) / "protocol.json").read_text())

    if protocol.get("schema") != SCHEMA or protocol.get("training_sources") != [
        "uvdoc-raw"
    ]:
        raise ValueError("Illumination data must have UVDoc-only provenance")

    for item in protocol["textures"]:
        if not re.fullmatch(
            r"UVDoc_raw/textures/(?:0[6-9]|[1-5]\d)-[^/]+\.png", item["name"]
        ):
            raise ValueError("Unexpected texture source in illumination protocol")

    return protocol


def download_textures(output, budget_bytes):
    output = Path(output)
    protocol = load_protocol(output)
    textures = protocol["textures"]
    receipt = {"complete": False, "protocol_sha256": sha256(output / "protocol.json")}
    reader = None

    try:
        reader = RangeReader(budget_bytes=budget_bytes)

        if (
            reader.etag != protocol["archive"]["etag"]
            or reader.size != protocol["archive"]["archive_bytes"]
        ):
            raise ValueError("UVDoc archive differs from the frozen index")

        with zipfile.ZipFile(reader) as archive:
            for number, item in enumerate(textures):
                path = output / "textures" / Path(item["name"]).name
                data = (
                    path.read_bytes()
                    if path.exists()
                    else read_member(archive, item["name"])
                )

                if (
                    len(data) != item["bytes"]
                    or zlib.crc32(data) & 0xFFFFFFFF != item["crc32"]
                ):
                    raise ValueError("UVDoc texture length or CRC mismatch")

                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)

                print(
                    json.dumps(
                        {"textures_verified": number + 1, "total": len(textures)}
                    ),
                    flush=True,
                )

        receipt["complete"] = True
    finally:
        if reader is not None:
            receipt["transfer"] = reader.receipt()
            reader.close()

        write_json(output / "download-state.json", receipt)

    return receipt


def rectify_lighting(output, raw, annotations):
    output, raw, annotations = Path(output), Path(raw), Path(annotations)
    protocol = load_protocol(output)

    if (output / "manifest.json").exists():
        raise FileExistsError("Rectified illumination dataset is already prepared")

    if not json.loads((output / "download-state.json").read_text())["complete"]:
        raise ValueError("Textures must be complete before rectification")

    for item in protocol["textures"]:
        path = output / "textures" / Path(item["name"]).name
        data = path.read_bytes()

        if len(data) != item["bytes"] or zlib.crc32(data) & 0xFFFFFFFF != item["crc32"]:
            raise ValueError("Texture data changed after download")

    height, width = OUTPUT_HW
    row, column = np.meshgrid(
        np.linspace(0, 88, height), np.linspace(0, 60, width), indexing="ij"
    )
    query = np.stack((column, row), axis=-1)
    records = []

    for item in protocol["geometries"]:
        identifier = item["id"]

        if not re.fullmatch(r"(?:0[0-8]|10)_\d{5}_1", identifier):
            raise ValueError("Only development captures may enter lighting preparation")

        source = raw / "samples/rgb" / (identifier + ".png")
        marker = raw / "samples/uv" / (identifier + ".png")
        annotation = annotations / (identifier + ".npz")
        image = read_rgb(source)
        paper = uv_paper_mask(read_rgb(marker))

        with np.load(annotation, allow_pickle=False) as arrays:
            grid = resize_points(arrays["xy"], (512, 512), image.shape[:2])

        if grid.shape != (89, 61, 2) or not np.isfinite(grid).all():
            raise ValueError(
                "Lighting rectification needs complete UVDoc training grids"
            )

        mapping, _ = bilinear_samples(grid, query)
        warped, inside = bilinear_samples(image, mapping)
        support, _ = bilinear_samples(paper.astype(float), mapping)
        valid = inside & (support > 0.99)
        relative = Path("shading") / (identifier + ".png")
        validity = Path("valid") / (identifier + ".png")
        write_rgb(output / relative, warped)
        write_rgb(output / validity, valid.astype(np.float32))
        records.append(
            {
                **item,
                "shading_path": relative.as_posix(),
                "valid_path": validity.as_posix(),
                "source_dataset": "uvdoc-raw",
                "source_rgb_sha256": sha256(source),
                "annotation_sha256": sha256(annotation),
                "marker_sha256": sha256(marker),
                "shading_sha256": sha256(output / relative),
                "valid_sha256": sha256(output / validity),
                "valid_fraction": float(valid.mean()),
            }
        )

        if len(records) % 50 == 0:
            print(json.dumps({"rectified": len(records)}), flush=True)

    manifest = {
        "schema": SCHEMA,
        "protocol_sha256": sha256(output / "protocol.json"),
        "source_dataset": "uvdoc-raw",
        "output_hw": list(OUTPUT_HW),
        "textures": [
            {
                **item,
                "path": "textures/" + Path(item["name"]).name,
                "sha256": sha256(output / "textures" / Path(item["name"]).name),
            }
            for item in protocol["textures"]
        ],
        "samples": records,
        "source_sha256": sha256(__file__),
        "annotation_role": "training/validation reference preparation only; not inference inputs",
    }
    write_json(output / "manifest.json", manifest)
    return {"samples": len(records), "textures": len(protocol["textures"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "download", "rectify"))
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--index", default="artifacts/quality-diagnosis/uvdoc-archive-index.json"
    )
    parser.add_argument("--sessions", default="data/uvdoc-session-protocol.json")
    parser.add_argument("--raw", default="data/uvdoc-raw-development")
    parser.add_argument(
        "--annotations", default="data/uvdoc-interior-512/dense_annotations"
    )
    parser.add_argument("--budget-bytes", type=int, default=256 * 1024**2)
    args = parser.parse_args()

    if args.stage == "plan":
        result = create_plan(args.index, args.sessions, args.output)
        result = {key: result[key] for key in ("geometry_counts", "texture_counts")}
    elif args.stage == "download":
        result = download_textures(args.output, args.budget_bytes)
    else:
        result = rectify_lighting(args.output, args.raw, args.annotations)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
