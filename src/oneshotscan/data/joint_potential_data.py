"""Compact, resumable RGB compositions for joint categorical geometry training."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.rgb_data import RGBPages, file_hash, load_rgb_manifest
from oneshotscan.geometry.joint_potentials import JointPotentialConfig, quantize_targets


SCHEMA = "oneshotscan-joint-potential-training-cache-v1"


def stream_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def preparation_sources():
    root = Path(__file__).resolve().parents[1]
    names = (
        "data/joint_potential_data.py",
        "data/fixed_training.py",
        "data/rgb_data.py",
        "geometry/joint_potentials.py",
        "aspect/shape.py",
    )
    return {name: file_hash(root / name) for name in names}


def row_hash(image, target, aspect):
    digest = hashlib.sha256()

    for value in (image, target, np.asarray(aspect, dtype=np.float32)):
        digest.update(np.asarray(value).tobytes())

    return digest.hexdigest()


def expected_shapes(count, configuration):
    height, width = configuration.grid_hw
    edge = configuration.image_edge
    return {
        "images": (int(count), 3, int(edge), int(edge)),
        "targets": (int(count), int(height * width), 2),
        "log_aspect": (int(count),),
    }


def storage_bytes(shapes):
    return sum(
        int(np.prod(shape)) * (1 if name == "images" else 4) + 256
        for name, shape in shapes.items()
    )


def write_exclusive_json(path, payload):
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(
    manifest,
    output,
    *,
    image_edge=512,
    views=2,
    seed=21231,
    max_cache_bytes=3_600_000_000,
    resume=False,
):
    import torch

    if (
        type(views) is not int
        or views < 1
        or type(max_cache_bytes) is not int
        or max_cache_bytes < 1
    ):
        raise ValueError("View count and cache byte limit must be positive integers")

    configuration = JointPotentialConfig(image_edge=image_edge)
    configuration.validate()
    manifest, output = Path(manifest), Path(output)
    payload = load_rgb_manifest(manifest)
    training = [entry for entry in payload["samples"] if entry["split"] == "train"]
    validation = [
        entry for entry in payload["samples"] if entry["split"] == "validation"
    ]
    training_ids = {entry["id"] for entry in training}
    validation_ids = {entry["id"] for entry in validation}

    if training_ids & validation_ids or not training or not validation:
        raise ValueError("Training capture IDs must be isolated from development")

    if {entry["source_dataset"] for entry in training} != {"doc3d", "uvdoc-raw"}:
        raise ValueError(
            "Joint training requires the permitted Doc3D and UVDoc sources"
        )

    count = len(training) * views
    shapes = expected_shapes(count, configuration)
    required = storage_bytes(shapes) + count * 2048

    if required > max_cache_bytes:
        raise ValueError(
            "The requested cache exceeds its byte budget before allocation"
        )

    identity = {
        "schema": SCHEMA,
        "manifest_sha256": file_hash(manifest),
        "configuration": configuration.to_dict(),
        "views_per_capture": views,
        "seed": seed,
        "training_ids": sorted(training_ids),
        "validation_ids": sorted(validation_ids),
        "sources": preparation_sources(),
        "image_encoding": (
            f"rounded uint8 RGB after {image_edge}-square area resampling"
        ),
        "target_coordinate_frame": "unit source-photo axes; canonical material orientation",
        "analysis_coordinate_frame": "square640 pixels for loss reporting only",
        "max_cache_bytes": max_cache_bytes,
    }
    identity_json = json.dumps(identity, sort_keys=True)
    identity = json.loads(identity_json)

    if output.exists():
        if not resume or (output / "report.json").exists():
            raise FileExistsError(
                "Inspect existing cache before a strict incomplete resume"
            )

        saved = json.loads((output / "identity.json").read_text())

        if json.dumps(saved, sort_keys=True) != identity_json:
            raise ValueError("The incomplete cache identity differs from this request")
    else:
        if resume:
            raise FileNotFoundError("The requested incomplete cache does not exist")

        output.mkdir(parents=True)
        write_exclusive_json(output / "identity.json", identity)

    arrays = {}

    for name, shape in shapes.items():
        path = output / f"{name}.npy"
        dtype = np.uint8 if name == "images" else np.float32

        if path.exists():
            array = np.load(path, mmap_mode="r+", allow_pickle=False)

            if array.shape != shape or array.dtype != dtype:
                raise ValueError(
                    "An incomplete cache array has the wrong shape or dtype"
                )
        else:
            array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)

        arrays[name] = array

    journal = output / "rows.jsonl"
    records = []

    if journal.exists():
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            row = len(records)

            if record["row"] != row or row >= count:
                raise ValueError("The cache journal is not a complete ordered prefix")

            actual = row_hash(
                arrays["images"][row], arrays["targets"][row], arrays["log_aspect"][row]
            )

            if actual != record["row_sha256"]:
                raise ValueError("A completed cache row differs from its journal")

            records.append(record)

    pages = RGBPages(manifest, "train", seed=seed)

    if pages.entries != training:
        raise ValueError("The RGB loader changed training capture order")

    with journal.open("a" if resume else "x") as stream:
        for row in range(len(records), count):
            index, view = divmod(row, views)
            entry = pages.entries[index]
            pages.rng = np.random.default_rng(seed + 7919 * row)
            image, _, xy = pages.composition(index, isotropic_augmentation=True)
            target, ratio = canonical_target(xy, pages.samples[index]["xyz"])
            target = (
                cv2.resize(
                    target, configuration.grid_hw[::-1], interpolation=cv2.INTER_LINEAR
                )
                .reshape(-1, 2)
                .astype(np.float32)
            )
            target /= pages.input_hw[0] - 1
            quantize_targets(torch.from_numpy(target), configuration)
            resized = cv2.resize(
                image, (image_edge, image_edge), interpolation=cv2.INTER_AREA
            )
            encoded = (
                np.rint(np.clip(resized, 0, 1) * 255)
                .astype(np.uint8)
                .transpose(2, 0, 1)
            )
            aspect = np.float32(np.log(ratio))
            arrays["images"][row] = encoded
            arrays["targets"][row] = target
            arrays["log_aspect"][row] = aspect

            for array in arrays.values():
                array.flush()

            record = {
                "row": row,
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "view": view,
                "prepared_sample_sha256": entry["sha256"],
                "row_sha256": row_hash(encoded, target, aspect),
                "composed_analysis_rgb_sha256": hashlib.sha256(
                    image.tobytes()
                ).hexdigest(),
            }
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            records.append(record)

            if (row + 1) % 100 == 0 or row + 1 == count:
                print(
                    json.dumps({"prepared_rows": row + 1, "total": count}), flush=True
                )

    files = {
        name: {
            "path": f"{name}.npy",
            "sha256": stream_hash(output / f"{name}.npy"),
            "bytes": (output / f"{name}.npy").stat().st_size,
        }
        for name in arrays
    }
    report = {
        "identity": identity,
        "complete": True,
        "scope": "training compositions only; no native development qualification",
        "captures": len(training),
        "rows": count,
        "training_captures_by_source": {
            source: sum(entry["source_dataset"] == source for entry in training)
            for source in ("doc3d", "uvdoc-raw")
        },
        "validation_capture_count": len(validation),
        "training_validation_capture_overlap": 0,
        "files": files,
        "rows_journal_sha256": stream_hash(journal),
        "storage_bytes": sum(record["bytes"] for record in files.values()),
        "records": records,
        "black_background_policy": "the input manifest retains the previously filtered Doc3D corpus",
    }
    write_exclusive_json(output / "report.json", report)
    return report


def load_cache(path):
    path = Path(path)
    report = json.loads((path / "report.json").read_text())

    if not report["complete"] or report["identity"]["schema"] != SCHEMA:
        raise ValueError("The training cache is incomplete or has an unknown schema")

    if stream_hash(path / "rows.jsonl") != report["rows_journal_sha256"]:
        raise ValueError("The training cache journal changed")

    arrays = {}
    configuration = JointPotentialConfig(**report["identity"]["configuration"])
    shapes = expected_shapes(report["rows"], configuration)

    for name, receipt in report["files"].items():
        expected_path = f"{name}.npy"

        if name not in shapes or receipt["path"] != expected_path:
            raise ValueError("Unexpected array path in the training cache")

        array_path = path / expected_path

        if (
            array_path.stat().st_size != receipt["bytes"]
            or stream_hash(array_path) != receipt["sha256"]
        ):
            raise ValueError("A training cache array differs from its receipt")

        array = np.load(array_path, mmap_mode="r", allow_pickle=False)
        dtype = np.uint8 if name == "images" else np.float32

        if array.shape != shapes[name] or array.dtype != dtype:
            raise ValueError("A training array has an unexpected shape or dtype")

        arrays[name] = array

    if set(arrays) != set(shapes) or len(report["records"]) != report["rows"]:
        raise ValueError("The training cache is missing arrays or row records")

    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-edge", type=int, default=512)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--seed", type=int, default=21231)
    parser.add_argument("--max-cache-bytes", type=int, default=3_600_000_000)
    parser.add_argument("--resume", action="store_true")
    report = prepare(**vars(parser.parse_args()))
    print(
        "CACHE",
        json.dumps(
            {name: report[name] for name in ("captures", "rows", "storage_bytes")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
