"""Recover missing camera-frame dimensions from verified local source images."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def prepare_native_frame_manifest(manifest, source_index, output):
    manifest = Path(manifest).resolve()
    source_index = Path(source_index).resolve()
    output = Path(output).absolute()

    if output.exists() or output.parent.resolve() != manifest.parent:
        raise ValueError("Use a new manifest beside the original for relative paths")

    payload = json.loads(manifest.read_text())
    sources = json.loads(source_index.read_text())
    indexed = {entry["id"]: entry for entry in sources["samples"]}

    if len(indexed) != len(sources["samples"]):
        raise ValueError("The raw source index has duplicate capture IDs")

    recovered = []

    for entry in payload["samples"]:
        if "native_rgb_hw" in entry:
            continue

        if entry["source_dataset"] != "doc3d" or entry["split"] != "train":
            raise ValueError("Only missing Doc3D training frames may be recovered")

        identifier = entry["id"].removeprefix("doc3d-")

        if identifier not in indexed:
            raise ValueError("The prepared capture is absent from the raw source index")

        raw = indexed[identifier]

        if raw.get("split") != "train":
            raise ValueError("The raw source capture must belong to training")

        path = (source_index.parent / raw["image"]).resolve()

        if not path.is_relative_to(source_index.parent):
            raise ValueError("Source images must remain inside their indexed root")

        expected = entry["source_sha256"]["image"]

        if raw["source_sha256"]["img"] != expected or file_sha256(path) != expected:
            raise ValueError(
                "The native image identity differs from the prepared capture"
            )

        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if pixels is None or min(pixels.shape[:2]) < 2:
            raise ValueError("The verified native RGB image could not be decoded")

        entry["native_rgb_hw"] = list(map(int, pixels.shape[:2]))
        recovered.append(
            {"id": entry["id"], "sha256": expected, "hw": entry["native_rgb_hw"]}
        )

    provenance = {
        "schema": "oneshotscan-native-frame-metadata-v1",
        "parent_manifest_sha256": file_sha256(manifest),
        "source_index_sha256": file_sha256(source_index),
        "recovered_frames": recovered,
        "geometry_arrays_changed": False,
        "split_assignments_changed": False,
        "frame_source": "decoded local native RGB; identity verified against prepared capture",
    }
    payload["native_frame_metadata"] = provenance

    with output.open("x") as stream:
        stream.write(json.dumps(payload, indent=2) + "\n")

    return {
        "output": str(output),
        "output_sha256": file_sha256(output),
        "recovered": len(recovered),
        "parent_manifest_sha256": provenance["parent_manifest_sha256"],
        "source_index_sha256": provenance["source_index_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-index", required=True)
    parser.add_argument("--output", required=True)
    print(json.dumps(prepare_native_frame_manifest(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
