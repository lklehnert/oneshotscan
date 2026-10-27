"""Prepare an authorized Doc3D subcollection for ordinary-RGB supervision.

The native distribution stores img/PNG, bm/MAT and wc/EXR. A local index
explicitly supplies mesh-disjoint splits and the backward-map pixel convention.
No download, login, or acceptance of dataset conditions is performed here.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import load_mat_array, read_rgb, write_json
from oneshotscan.geometry.resample import bilinear_samples, masked_bilinear_samples
from oneshotscan.data.rgb_data import (
    INPUT_HW,
    SCHEMA,
    file_hash,
    load_rgb_manifest,
    safe_path,
)


INDEX_SCHEMA = "oneshotscan-authorized-doc3d-index-v1"
GRID_HW = (89, 61)
CONVENTIONS = {"zero-center": 0.0, "one-center": 1.0, "pixel-edge": 0.5}
PRIMARY_SOURCE = "https://github.com/cvlab-stonybrook/doc3D-dataset/blob/master/demo.py"


def read_index(path):
    path = Path(path).resolve()
    payload = json.loads(path.read_text())
    samples = payload.get("samples", [])

    if (
        payload.get("schema") != INDEX_SCHEMA
        or payload.get("source_dataset") != "doc3d"
        or payload.get("bm_convention") not in CONVENTIONS
        or payload.get("bm_uv_domain") not in {"one-step-to-one", "zero-to-one"}
        or not samples
    ):
        raise ValueError("Doc3D import needs an explicit authorized subset index")

    reference = np.asarray(payload.get("bm_reference_hw"), dtype=float)

    if (
        reference.shape != (2,)
        or not np.isfinite(reference).all()
        or (reference < 2).any()
    ):
        raise ValueError(
            "Doc3D backward maps require their declared reference height/width"
        )

    identifiers = set()
    meshes = {}

    for item in samples:
        identifier = item.get("id", "")
        mesh = item.get("mesh_id", "")
        split = item.get("split")

        if (
            not identifier
            or Path(identifier).name != identifier
            or identifier in {".", ".."}
            or identifier in identifiers
            or not isinstance(mesh, str)
            or not mesh
            or split not in {"train", "validation"}
        ):
            raise ValueError(
                "Doc3D records need unique plain IDs and mesh-disjoint development splits"
            )

        if mesh in meshes and meshes[mesh] != split:
            raise ValueError("A Doc3D mesh cannot cross train and validation splits")

        meshes[mesh] = split
        identifiers.add(identifier)

        keys = ["image", "backward_map", "world_coordinates"]

        if "uv" in item:
            keys.append("uv")

        for key in keys:
            safe_path(path.parent, item[key])

    return payload


def material_queries(shape, output_hw=GRID_HW):
    row, column = np.meshgrid(
        np.linspace(0, shape[0] - 1, output_hw[0]),
        np.linspace(0, shape[1] - 1, output_hw[1]),
        indexing="ij",
    )
    return np.stack((column, row), axis=-1)


def complete_material_domain(backward, domain):
    """Include material zero when map samples start one material step inward."""
    if domain == "zero-to-one":
        return backward

    if domain != "one-step-to-one" or min(backward.shape[:2]) < 2:
        raise ValueError("Unknown or undersampled Doc3D material domain")

    extended = np.empty(
        (backward.shape[0] + 1, backward.shape[1] + 1, 2), dtype=backward.dtype
    )
    extended[1:, 1:] = backward
    extended[0, 1:] = 2 * backward[0] - backward[1]
    extended[1:, 0] = 2 * backward[:, 0] - backward[:, 1]
    extended[0, 0] = (
        4 * backward[0, 0] - 2 * backward[0, 1] - 2 * backward[1, 0] + backward[1, 1]
    )
    return extended


def _paper_mask(backward, image_hw):
    loop = np.concatenate(
        (backward[0], backward[1:, -1], backward[-1, -2::-1], backward[-2:0:-1, 0])
    )
    mask = np.zeros(image_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(loop).astype(np.int32)], 1)
    return mask.astype(bool)


def supported_world_grid(world, xy):
    """Use supported WC samples; extrapolate missing outer XYZ labels only.

    Rasterized world coordinates can omit the exact material edge. The RGB and
    xy extent are kept intact. Interior holes remain a rejection condition.
    """
    mask = np.max(np.abs(world), axis=-1) > 0
    sampled, supported = masked_bilinear_samples(world, xy, mask)
    values = sampled.reshape(*GRID_HW, 3)
    supported = supported.reshape(GRID_HW)
    missing = ~supported

    if missing[1:-1, 1:-1].any():
        raise ValueError("Doc3D interior WC supervision has unsupported queries")

    replacements = []

    for row, column in np.argwhere(missing):
        proposals = []

        if row == 0 and supported[1, column] and supported[2, column]:
            proposals.append(2 * values[1, column] - values[2, column])

        if row == GRID_HW[0] - 1 and supported[-2, column] and supported[-3, column]:
            proposals.append(2 * values[-2, column] - values[-3, column])

        if column == 0 and supported[row, 1] and supported[row, 2]:
            proposals.append(2 * values[row, 1] - values[row, 2])

        if column == GRID_HW[1] - 1 and supported[row, -2] and supported[row, -3]:
            proposals.append(2 * values[row, -2] - values[row, -3])

        if not proposals:
            raise ValueError("Doc3D edge WC has no supported inward extrapolation")

        replacements.append((row, column, np.mean(proposals, axis=0)))

    for row, column, value in replacements:
        values[row, column] = value

    if not np.isfinite(values).all():
        raise ValueError("Doc3D material-frame WC labels are nonfinite")

    return values, int(missing.sum())


def native_uv_labels(path, backward, domain, image_hw):
    """Check declared BM conventions against native UV before using dense labels."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if (
        raw is None
        or raw.ndim != 3
        or raw.shape[-1] < 3
        or raw.shape[:2] != tuple(image_hw)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Doc3D UV requires finite image-aligned EXR channels")

    # The author distribution read through OpenCV stores support/V/U. The V
    # channel points upward; our paper coordinates point down from the top edge.
    support = raw[..., 0] > 0.5
    material = np.stack((raw[..., 2], 1 - raw[..., 1]), axis=-1)
    rows = np.arange(12, backward.shape[0] - 12, 12)
    columns = np.arange(12, backward.shape[1] - 12, 12)
    row, column = np.meshgrid(rows, columns, indexing="ij")
    sampled, valid = masked_bilinear_samples(
        material, backward[row, column].reshape(-1, 2), support
    )

    if domain == "one-step-to-one":
        expected = np.stack(
            (
                (column + 1) / backward.shape[1],
                (row + 1) / backward.shape[0],
            ),
            axis=-1,
        ).reshape(-1, 2)
    elif domain == "zero-to-one":
        expected = np.stack(
            (
                column / (backward.shape[1] - 1),
                row / (backward.shape[0] - 1),
            ),
            axis=-1,
        ).reshape(-1, 2)
    else:
        raise ValueError("Unknown Doc3D material-coordinate domain")

    errors = np.linalg.norm(sampled[valid] - expected[valid], axis=-1)

    if len(errors) < 0.9 * len(expected) or np.quantile(errors, 0.95) > 0.003:
        raise ValueError("Native UV disagrees with the declared BM convention")

    return (
        material.astype(np.float32),
        support,
        {
            "scored_nodes": len(errors),
            "supported_fraction": float(valid.mean()),
            "paper_uv_median": float(np.median(errors)),
            "paper_uv_p95": float(np.quantile(errors, 0.95)),
        },
    )


def _write_cache_sample(destination, arrays, remaining_bytes):
    """Serialize before writing so a requested cache budget is never exceeded."""
    with BytesIO() as encoded:
        np.savez_compressed(encoded, **arrays)
        content = encoded.getvalue()

    if remaining_bytes is not None and len(content) > remaining_bytes:
        raise OSError("Doc3D cache byte budget would be exceeded")

    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True)

    with destination.open("xb") as stream:
        stream.write(content)

    return len(content)


def prepare_doc3d_subset(
    index, output, *, limit=1000, input_size=320, max_cache_bytes=None
):
    """Import existing local files and skip scenes with nearly black backgrounds."""
    if type(input_size) is not int or not 128 <= input_size <= 1024 or input_size % 32:
        raise ValueError("Doc3D preparation needs a 128..1024 multiple-of-32 frame")

    if max_cache_bytes is not None and (
        type(max_cache_bytes) is not int or max_cache_bytes <= 0
    ):
        raise ValueError("Doc3D cache byte budget must be a positive integer")

    output_hw = (input_size, input_size)
    index, output = Path(index).resolve(), Path(output)
    payload = read_index(index)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Doc3D preparation requires a fresh output directory")

    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Doc3D subset limit must be a positive integer")

    records, rejected = [], []
    cache_bytes = 0
    output.mkdir(parents=True)
    offset = CONVENTIONS[payload["bm_convention"]]
    reference = np.asarray(payload["bm_reference_hw"], dtype=float)

    for item in payload["samples"][:limit]:
        identifier = item["id"]
        paths = {
            key: safe_path(index.parent, item[key])
            for key in ("image", "backward_map", "world_coordinates")
        }
        image = read_rgb(paths["image"])
        backward = np.asarray(load_mat_array(paths["backward_map"], "bm"), dtype=float)

        if (
            backward.ndim != 3
            or backward.shape[-1] != 2
            or not np.isfinite(backward).all()
        ):
            raise ValueError(f"Invalid native Doc3D backward map: {identifier}")

        backward = (backward - offset + 0.5) * np.asarray(
            image.shape[1::-1]
        ) / reference[::-1] - 0.5
        dense_material = None
        dense_support = None
        uv_agreement = None

        if "uv" in item:
            paths["uv"] = safe_path(index.parent, item["uv"])
            try:
                dense_material, dense_support, uv_agreement = native_uv_labels(
                    paths["uv"], backward, payload["bm_uv_domain"], image.shape[:2]
                )
            except ValueError as error:
                rejected.append({"id": identifier, "reason": str(error)})
                continue

        backward = complete_material_domain(backward, payload["bm_uv_domain"])
        bounds = np.asarray(image.shape[1::-1], dtype=float)

        if (backward < -1).any() or (backward > bounds).any():
            rejected.append(
                {
                    "id": identifier,
                    "reason": "page grid extends outside the source photo",
                }
            )
            continue

        mask = _paper_mask(backward, image.shape[:2])
        background = image[~mask]

        if not len(background) or len(background) < 0.03 * mask.size:
            rejected.append(
                {"id": identifier, "reason": "insufficient visible background context"}
            )
            continue

        black_fraction = float((background.max(axis=-1) <= 8 / 255).mean())

        if black_fraction >= 0.8:
            rejected.append(
                {
                    "id": identifier,
                    "reason": "predominantly pure-black background",
                    "black_fraction": black_fraction,
                }
            )
            continue

        # OpenCV reads the original WC EXR channels as Z/Y/X. Reorder once,
        # before deriving the auxiliary material-frame shape during training.
        world = cv2.imread(str(paths["world_coordinates"]), cv2.IMREAD_UNCHANGED)

        if (
            world is None
            or world.ndim != 3
            or world.shape[:2] != image.shape[:2]
            or world.shape[-1] not in {3, 4}
            or not np.isfinite(world).all()
        ):
            raise ValueError(
                f"Doc3D WC EXR requires finite image-aligned data: {identifier}"
            )

        # Some EXRs include a constant alpha channel, including the background.
        # Only the coordinate channels establish surface support.
        world = world[..., :3][..., ::-1]
        queries = material_queries(backward.shape[:2])
        xy, inside = bilinear_samples(backward, queries.reshape(-1, 2))

        try:
            if not inside.all():
                raise ValueError("Doc3D material queries extend outside the map")

            xyz, extrapolated = supported_world_grid(world, xy)
        except ValueError as error:
            rejected.append({"id": identifier, "reason": str(error)})
            continue

        xy = xy.reshape(*GRID_HW, 2)
        xyz = xyz.astype(np.float32)
        image_hw = np.asarray(image.shape[1::-1], dtype=float)
        xy = (xy + 0.5) * np.asarray(output_hw[::-1]) / image_hw - 0.5
        rgb = cv2.resize(image, output_hw[::-1], interpolation=cv2.INTER_AREA)
        visible = (
            cv2.resize(
                mask.astype(np.uint8), output_hw[::-1], interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        relative = f"samples/doc3d-{identifier}.npz"
        destination = output / relative
        fields = {}

        if dense_material is not None:
            resized_support = cv2.resize(
                dense_support.astype(np.float32),
                output_hw[::-1],
                interpolation=cv2.INTER_LINEAR,
            )
            material = cv2.resize(
                dense_material * dense_support[..., None],
                output_hw[::-1],
                interpolation=cv2.INTER_LINEAR,
            ) / np.maximum(resized_support[..., None], 1e-6)
            visible &= resized_support >= 1 - 1e-6
            fields["material_uv"] = np.where(visible[..., None], material, 0).astype(
                np.float32
            )

        arrays = {
            "rgb": np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8),
            "visible": visible,
            "xy": xy.astype(np.float32),
            "xyz": xyz,
            **fields,
        }
        remaining = None if max_cache_bytes is None else max_cache_bytes - cache_bytes
        cache_bytes += _write_cache_sample(destination, arrays, remaining)
        records.append(
            {
                "id": "doc3d-" + identifier,
                "geometry_id": "doc3d-" + item["mesh_id"],
                "source_dataset": "doc3d",
                "split": item["split"],
                "path": relative,
                "sha256": file_hash(destination),
                "source_sha256": {key: file_hash(path) for key, path in paths.items()},
                "black_background_fraction": black_fraction,
                "world_boundary_extrapolated_nodes": extrapolated,
                "native_uv_agreement": uv_agreement,
                "material_uv_source": (
                    "native dense UV EXR"
                    if dense_material is not None
                    else "rasterized material lattice"
                ),
            }
        )

    manifest = {
        "schema": SCHEMA,
        "input_hw": list(output_hw),
        "training_sources": ["doc3d"],
        "samples": records,
        "textures": [],
        "source_index_sha256": file_hash(index),
        "cache_bytes": cache_bytes,
        "max_cache_bytes": max_cache_bytes,
        "pixel_convention": payload["bm_convention"],
        "bm_reference_hw": payload["bm_reference_hw"],
        "bm_uv_domain": payload["bm_uv_domain"],
        "material_extent": "complete [0, 1] x [0, 1] after declared domain conversion",
        "primary_format_source": PRIMARY_SOURCE,
        "background_policy": (
            "skip >=80% near-black background pixels; preserve accepted original RGB"
        ),
        "annotation_role": (
            "boundary/grid/shape supervision only; no markers or labels at inference"
        ),
        "source_sha256": file_hash(__file__),
        "rejected": rejected,
    }
    write_json(output / "manifest.json", manifest)
    return {
        "accepted": len(records),
        "rejected": len(rejected),
        "manifest_sha256": file_hash(output / "manifest.json"),
    }


def _mixed_rgb_plan(manifests):
    payloads = [(Path(path).resolve(), load_rgb_manifest(path)) for path in manifests]

    if not payloads:
        raise ValueError("Mixed RGB preparation needs at least one manifest")

    frames = {tuple(payload.get("input_hw", INPUT_HW)) for _, payload in payloads}

    if len(frames) != 1:
        raise ValueError("Mixed RGB corpora need matching image frames")

    input_hw = next(iter(frames))

    if (
        len(input_hw) != 2
        or input_hw[0] != input_hw[1]
        or any(type(value) is not int or not 32 <= value <= 1024 for value in input_hw)
    ):
        raise ValueError("Mixed RGB corpora need a valid square image frame")

    records, textures = [], []
    identifiers, geometries, families = set(), {}, {}
    texture_keys, sources = set(), set()

    for manifest, payload in payloads:
        for item in payload["samples"]:
            source = item["source_dataset"]

            if item["id"] in identifiers:
                raise ValueError("Mixed RGB corpora need unique IDs")

            split, geometry = item["split"], item["geometry_id"]

            if geometry in geometries and geometries[geometry] != split:
                raise ValueError(
                    "Mixed RGB geometry must remain development-split disjoint"
                )

            source_path = safe_path(manifest.parent, item["path"])

            if file_hash(source_path) != item["sha256"]:
                raise ValueError("Prepared RGB sample has changed")

            records.append({**item, "path": str(source_path)})
            identifiers.add(item["id"])
            geometries[geometry] = split
            sources.add(source)

        for item in payload.get("textures", []):
            family, split = item["family"], item["split"]

            if family in families and families[family] != split:
                raise ValueError("Mixed RGB texture families must stay split-disjoint")

            families[family] = split
            source_path = Path(item["path"])

            if not source_path.is_absolute():
                source_path = safe_path(manifest.parent, item["path"])

            if file_hash(source_path) != item["sha256"]:
                raise ValueError("Prepared RGB texture has changed")

            key = (item["sha256"], family, split)

            if key not in texture_keys:
                textures.append({**item, "path": str(source_path.resolve())})
                texture_keys.add(key)

    return {
        "schema": SCHEMA,
        "input_hw": list(input_hw),
        "training_sources": sorted(sources),
        "samples": records,
        "textures": textures,
        "parent_manifest_sha256": {str(path): file_hash(path) for path, _ in payloads},
    }


def merge_rgb_manifests(manifests, output):
    """Copy mixed RGB samples and retain verified source and split declarations."""
    import shutil

    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Mixed RGB preparation requires a fresh directory")

    payload = _mixed_rgb_plan(manifests)
    output.mkdir(parents=True)
    (output / "samples").mkdir()

    for record in payload["samples"]:
        source_path = record["path"]
        record["path"] = f"samples/{record['id']}.npz"
        shutil.copyfile(source_path, output / record["path"])

    write_json(output / "manifest.json", payload)
    return {
        "samples": len(payload["samples"]),
        "training_sources": payload["training_sources"],
    }


def index_rgb_manifests(manifests, output_manifest):
    """Reference immutable caches below a common root without copying their bytes."""
    output_manifest = Path(output_manifest)

    if output_manifest.exists() or output_manifest.is_symlink():
        raise FileExistsError("Mixed RGB indexing requires a fresh manifest")

    root = output_manifest.parent.resolve()
    payload = _mixed_rgb_plan(manifests)

    for record in payload["samples"]:
        source_path = Path(record["path"])

        if not source_path.is_relative_to(root):
            raise ValueError("Indexed RGB samples must remain inside the manifest root")

        record["path"] = source_path.relative_to(root).as_posix()

    payload["storage_policy"] = "references hash-verified existing cache files"
    write_json(output_manifest, payload)
    return {
        "samples": len(payload["samples"]),
        "input_hw": payload["input_hw"],
        "training_sources": payload["training_sources"],
        "manifest_sha256": file_hash(output_manifest),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--input-size", type=int, default=320)
    parser.add_argument("--max-cache-bytes", type=int)
    arguments = parser.parse_args()
    print(json.dumps(prepare_doc3d_subset(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
