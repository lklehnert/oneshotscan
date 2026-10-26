"""Rebuild a prepared RGB corpus at higher detail using verified native assets."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.doc3d_data import _paper_mask as page_polygon
from oneshotscan.data.doc3d_data import native_uv_labels, read_index
from oneshotscan.data.io import (
    convert_annotation_coordinates,
    load_mat_array,
    read_rgb,
    write_json,
)
from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.geometry.render import Mesh, rasterize


def grid_material_labels(xy, image_hw):
    spec = GridSpec(*xy.shape[:2])
    mesh = Mesh(
        np.column_stack((xy.reshape(-1, 2), np.ones(spec.count))),
        spec.uv(),
        spec.triangles(),
    )
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), image_hw)
    raster = rasterize(mesh, camera)
    return np.nan_to_num(raster.uv).astype(np.float32), raster.valid


def source_lookup(indices):
    lookup = {}

    for index in indices:
        index = Path(index).resolve()
        payload = read_index(index)

        for entry in payload["samples"]:
            identifier = "doc3d-" + entry["id"]

            if identifier in lookup:
                raise ValueError("Native Doc3D indices contain repeated sample IDs")

            lookup[identifier] = (index.parent, payload, entry)

    return lookup


def resize_dense_labels(material_uv, visible, output_hw):
    size = tuple(output_hw[::-1])
    weight = cv2.resize(
        visible.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
    )
    weighted = np.where(visible[..., None], material_uv, 0).astype(np.float32)
    material = cv2.resize(weighted, size, interpolation=cv2.INTER_LINEAR)
    material /= np.maximum(weight[..., None], 1e-8)
    return material, weight >= 1 - 1e-6


def rebuild_sample(entry, original, source_hw, output_hw, uvdoc_root, doc3d_sources):
    """Retain geometry identities and split assignments; replace image pixels."""
    if entry["source_dataset"] == "uvdoc-raw":
        path = safe_path(uvdoc_root, entry["id"] + ".png")
        expected_hash = entry["source_rgb_sha256"]
    elif entry["source_dataset"] == "doc3d":
        root, index, native = doc3d_sources[entry["id"]]
        path = safe_path(root, native["image"])
        expected_hash = entry["source_sha256"]["image"]
    else:
        raise ValueError("Detail preparation requires UVDoc raw or Doc3D sources")

    if file_hash(path) != expected_hash:
        raise ValueError("Native RGB differs from the prepared sample provenance")

    image = read_rgb(path)
    output = dict(original)
    xy = resize_points(original["xy"], source_hw, output_hw).astype(np.float32)
    material, mask = grid_material_labels(xy, output_hw)
    policy = "material labels rasterized from the recorded full-page grid"

    if entry["source_dataset"] == "doc3d" and native.get("uv") is not None:
        backward_path = safe_path(root, native["backward_map"])
        uv_path = safe_path(root, native["uv"])

        for key, asset in (("backward_map", backward_path), ("uv", uv_path)):
            if file_hash(asset) != entry["source_sha256"][key]:
                raise ValueError(
                    "Native Doc3D labels differ from their recorded hashes"
                )

        backward = convert_annotation_coordinates(
            load_mat_array(backward_path, "bm"),
            tuple(index["bm_reference_hw"]),
            image.shape[:2],
            convention=index["bm_convention"],
        )
        dense, visible, _ = native_uv_labels(
            uv_path, backward, index["bm_uv_domain"], image.shape[:2]
        )
        material, supported = resize_dense_labels(dense, visible, output_hw)
        mask = page_polygon(xy, output_hw) & supported
        policy = "dense native UV checked against the declared backward map"

    output.update(
        blank=np.rint(
            cv2.resize(image, output_hw[::-1], interpolation=cv2.INTER_AREA) * 255
        ).astype(np.uint8),
        xy=xy,
        visible=mask,
        material_uv=material,
    )

    if entry["source_dataset"] == "doc3d":
        output["rgb"] = output["blank"].copy()

    receipt = {
        "native_rgb_hw": list(image.shape[:2]),
        "native_rgb_sha256": expected_hash,
        "image_pixels_from_original_capture": True,
        "geometry_policy": policy,
    }
    return output, receipt


def prepare_detail_corpus(
    manifest,
    output,
    native_rgb_root,
    doc3d_indices,
    *,
    input_size=640,
    max_cache_bytes=6_000_000_000,
):
    manifest, output = Path(manifest).resolve(), Path(output)
    native_rgb_root = Path(native_rgb_root).resolve()

    if output.exists() or output.is_symlink():
        raise FileExistsError("Detail preparation requires a fresh output directory")

    if type(input_size) is not int or input_size not in (320, 512, 640, 768):
        raise ValueError("Detail cache size must be 320, 512, 640 or 768")

    if type(max_cache_bytes) is not int or max_cache_bytes < 1:
        raise ValueError("Detail cache byte budget must be a positive integer")

    payload = load_rgb_manifest(manifest)
    sources = source_lookup(doc3d_indices)
    source_hw = tuple(payload["input_hw"])
    output_hw = (input_size, input_size)
    output.mkdir(parents=True)
    (output / "samples").mkdir()
    records, used_bytes = [], 0

    for entry in payload["samples"]:
        cached = safe_path(manifest.parent, entry["path"])

        if file_hash(cached) != entry["sha256"]:
            raise ValueError("Prepared RGB sample changed before detail reconstruction")

        with np.load(cached, allow_pickle=False) as arrays:
            original = {name: arrays[name] for name in arrays.files}

        sample, receipt = rebuild_sample(
            entry, original, source_hw, output_hw, native_rgb_root, sources
        )
        encoded = BytesIO()
        np.savez_compressed(encoded, **sample)
        content = encoded.getvalue()

        if used_bytes + len(content) > max_cache_bytes:
            raise ValueError(
                "Detail corpus would exceed its declared cache byte budget"
            )

        relative = f"samples/{entry['id']}.npz"
        path = output / relative
        path.write_bytes(content)
        used_bytes += len(content)
        records.append(
            {**entry, **receipt, "path": relative, "sha256": file_hash(path)}
        )

        if len(records) % 100 == 0:
            print(
                json.dumps({"samples": len(records), "cache_bytes": used_bytes}),
                flush=True,
            )

    textures = []

    for entry in payload["textures"]:
        path = Path(entry["path"])
        path = path if path.is_absolute() else safe_path(manifest.parent, entry["path"])

        if file_hash(path) != entry["sha256"]:
            raise ValueError(
                "Prepared RGB texture changed before detail reconstruction"
            )

        textures.append({**entry, "path": str(path.resolve())})

    result = {
        **payload,
        "samples": records,
        "textures": textures,
        "input_hw": list(output_hw),
        "parent_manifest_sha256": {str(manifest): file_hash(manifest)},
        "cache_bytes": used_bytes,
        "max_cache_bytes": max_cache_bytes,
        "preparation_policy": "original RGB resized directly; previous IDs and splits preserved",
    }
    write_json(output / "manifest.json", result)
    return {
        "samples": len(records),
        "cache_bytes": used_bytes,
        "input_hw": list(output_hw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument(
        "--doc3d-index", action="append", dest="doc3d_indices", required=True
    )
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--max-cache-bytes", type=int, default=6_000_000_000)
    arguments = parser.parse_args()
    print(json.dumps(prepare_detail_corpus(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
