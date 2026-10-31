"""Training-only RGB caches and trials for shape-indexed regression forests."""

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.geometry.shape_forest import (
    ShapeForestConfig,
    ShapeIndexedForest,
    analysis_gray,
    bilinear_pixels,
)


CACHE_SCHEMA = "oneshotscan-forest-training-cache-v2"
COORDINATE_GAUGE = "image-top-left material corner"
PERMITTED_SOURCES = {"doc3d", "uvdoc-raw"}


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def audit_splits(payload):
    samples = payload["samples"]
    train = [entry for entry in samples if entry["split"] == "train"]
    validation = [entry for entry in samples if entry["split"] == "validation"]
    train_ids = {entry["id"] for entry in train}
    validation_ids = {entry["id"] for entry in validation}
    train_geometry = {entry["geometry_id"] for entry in train}
    validation_geometry = {entry["geometry_id"] for entry in validation}
    train_textures = {
        entry["family"] for entry in payload["textures"] if entry["split"] == "train"
    }
    validation_textures = {
        entry["family"]
        for entry in payload["textures"]
        if entry["split"] == "validation"
    }

    if (
        len(train_ids) != len(train)
        or len(validation_ids) != len(validation)
        or train_ids & validation_ids
        or train_geometry & validation_geometry
        or train_textures & validation_textures
        or {entry["source_dataset"] for entry in train} != PERMITTED_SOURCES
    ):
        raise ValueError("Doc3D/UVDoc training and development must be disjoint")

    return {
        "training_capture_count": len(train),
        "validation_capture_count": len(validation),
        "training_sources": dict(Counter(entry["source_dataset"] for entry in train)),
        "capture_overlap": [],
        "geometry_overlap": [],
        "texture_family_overlap": [],
    }


def geometry_target(xy, xyz, source_hw, grid_hw):
    xy = np.asarray(xy, dtype=np.float32)
    xyz = np.asarray(xyz, dtype=np.float64)
    source_hw = np.asarray(source_hw)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or xyz.shape != (*xy.shape[:2], 3)
        or min(xy.shape[:2]) < 2
        or source_hw.shape != (2,)
        or (source_hw <= 0).any()
        or not np.isfinite(xy).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Finite source and material geometry are required for targets")

    row_length = np.linalg.norm(np.diff(xyz, axis=1), axis=-1).sum(axis=1)
    column_length = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(axis=0)
    width = float(np.median(row_length))
    height = float(np.median(column_length))

    if width <= 0 or height <= 0:
        raise ValueError("Material geometry must have positive width and height")

    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    xy = np.rot90(xy, origin)
    log_ratio = np.log(width / height) * (-1 if origin % 2 else 1)

    v, u = np.meshgrid(
        np.linspace(0, xy.shape[0] - 1, grid_hw[0]),
        np.linspace(0, xy.shape[1] - 1, grid_hw[1]),
        indexing="ij",
    )
    sites = np.stack((u, v), axis=-1).reshape(1, -1, 2)
    resized = bilinear_pixels(xy[None], sites)[0]
    normalized = (resized + 0.5) / source_hw[::-1]
    return np.concatenate((normalized.ravel(), [log_ratio])).astype(np.float32)


def create_training_arrays(output, count, analysis_edge, grid_hw):
    """Use Python dimensions so NumPy headers remain literal-evaluable."""
    output = Path(output)
    geometry_size = int(2 * np.prod(grid_hw) + 1)
    images = np.lib.format.open_memmap(
        output / "images.npy",
        mode="w+",
        dtype=np.float16,
        shape=(int(count), int(analysis_edge), int(analysis_edge)),
    )
    targets = np.lib.format.open_memmap(
        output / "targets.npy",
        mode="w+",
        dtype=np.float32,
        shape=(int(count), geometry_size),
    )
    return images, targets


def prepare(manifest, output, *, repeats=4, analysis_edge=320, seed=5101):
    from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest

    manifest, output = Path(manifest), Path(output)

    if type(repeats) is not int or not 1 <= repeats <= 16:
        raise ValueError(
            "One to sixteen training compositions per capture are required"
        )

    if type(analysis_edge) is not int or not 32 <= analysis_edge <= 1024:
        raise ValueError("The grayscale analysis edge must be an integer in 32..1024")

    payload = load_rgb_manifest(manifest)
    split_audit = audit_splits(payload)
    grid_hw = (89, 61)
    count = repeats * split_audit["training_capture_count"]
    estimated_bytes = count * (2 * analysis_edge**2 + 4 * (2 * np.prod(grid_hw) + 1))

    if estimated_bytes > 3_000_000_000:
        raise ValueError("The requested training cache exceeds its three-GB budget")

    output.mkdir(parents=True, exist_ok=False)
    pages = RGBPages(manifest, "train", seed=seed)
    images, targets = create_training_arrays(output, count, analysis_edge, grid_hw)
    rows = []
    started = time.perf_counter()

    for index, entry in enumerate(pages.entries):
        for repeat in range(repeats):
            row = index * repeats + repeat
            pages.rng = np.random.default_rng(
                np.random.SeedSequence([seed, index, repeat])
            )
            photo, _, xy = pages.composition(index, isotropic_augmentation=True)
            images[row] = analysis_gray(photo, analysis_edge)
            targets[row] = geometry_target(
                xy, pages.samples[index]["xyz"], pages.input_hw, grid_hw
            )
            rows.append(
                {
                    "id": entry["id"],
                    "source_dataset": entry["source_dataset"],
                    "geometry_id": entry["geometry_id"],
                    "prepared_sample_sha256": entry["sha256"],
                    "composition_index": repeat,
                    "gray_sha256": hashlib.sha256(images[row].tobytes()).hexdigest(),
                    "target_sha256": hashlib.sha256(targets[row].tobytes()).hexdigest(),
                }
            )

        if (index + 1) % 200 == 0:
            print(
                json.dumps({"prepared_captures": index + 1, "rows": len(rows)}),
                flush=True,
            )

    images.flush()
    targets.flush()
    del images, targets, pages
    gc.collect()
    metadata = {
        "schema": CACHE_SCHEMA,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "split_audit": split_audit,
        "split": "train",
        "analysis_edge": analysis_edge,
        "grid_hw": list(grid_hw),
        "prepared_source_hw": list(payload["input_hw"]),
        "repeats": repeats,
        "seed": seed,
        "target_coordinates": "(prepared source xy + 0.5) / prepared source WH",
        "coordinate_gauge": COORDINATE_GAUGE,
        "aspect_target": "median 3D material row arclength / column arclength after cyclic corner orientation",
        "isotropic_augmentation": True,
        "images_sha256": sha256(output / "images.npy"),
        "targets_sha256": sha256(output / "targets.npy"),
        "rows": rows,
        "wall_seconds": time.perf_counter() - started,
        "cache_bytes": sum(
            (output / name).stat().st_size for name in ("images.npy", "targets.npy")
        ),
    }
    write_json(output / "metadata.json", metadata)
    return metadata


def load_cache(path):
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text())

    if (
        metadata.get("schema") != CACHE_SCHEMA
        or metadata.get("coordinate_gauge") != COORDINATE_GAUGE
        or metadata.get("split") != "train"
        or {row["source_dataset"] for row in metadata["rows"]} != PERMITTED_SOURCES
        or sha256(path / "images.npy") != metadata["images_sha256"]
        or sha256(path / "targets.npy") != metadata["targets_sha256"]
    ):
        raise ValueError("The training cache identity or split has changed")

    images = np.load(path / "images.npy", mmap_mode="r", allow_pickle=False)
    targets = np.load(path / "targets.npy", mmap_mode="r", allow_pickle=False)
    count = len(metadata["rows"])

    if (
        images.shape != (count, metadata["analysis_edge"], metadata["analysis_edge"])
        or targets.shape != (count, 2 * np.prod(metadata["grid_hw"]) + 1)
        or images.dtype != np.float16
        or targets.dtype != np.float32
    ):
        raise ValueError("The training cache arrays have invalid shapes or dtypes")

    return images, targets, metadata


def fixed_eight_indices(rows, seed):
    rng = np.random.default_rng(seed)
    indices = []

    for source in sorted(PERMITTED_SOURCES):
        candidates = [
            index
            for index, row in enumerate(rows)
            if row["source_dataset"] == source and row["composition_index"] == 0
        ]
        rng.shuffle(candidates)
        selected_captures = set()

        for index in candidates:
            capture = rows[index]["id"]

            if capture in selected_captures:
                continue

            indices.append(index)
            selected_captures.add(capture)

            if len(selected_captures) == 4:
                break

        if len(selected_captures) != 4:
            raise ValueError("The capacity control requires four captures per source")

    return np.array(indices, dtype=np.int64)


def training_errors(prediction, targets, source_hw):
    differences = (prediction[:, :-1] - targets[:, :-1]).reshape(len(targets), -1, 2)
    distances = np.linalg.norm(differences * np.asarray(source_hw[::-1]), axis=-1)
    return {
        "mapping_training_nodes_prepared_px": {
            "median": float(np.median(distances)),
            "p95": float(np.quantile(distances, 0.95)),
            "maximum": float(distances.max()),
        },
        "aspect_relative_error": float(
            np.median(np.abs(np.exp(prediction[:, -1] - targets[:, -1]) - 1))
        ),
    }


def train(cache, output, *, stages=512, fixed_eight=False, seed=5101):
    output, cache = Path(output), Path(cache)
    images, targets, metadata = load_cache(cache)
    indices = (
        fixed_eight_indices(metadata["rows"], seed)
        if fixed_eight
        else np.arange(len(images))
    )
    images = np.asarray(images[indices], dtype=np.float32)
    targets = np.asarray(targets[indices], dtype=np.float32)
    config = ShapeForestConfig(
        grid_hw=tuple(metadata["grid_hw"]),
        stages=stages,
        feature_pool=256,
        depth=5,
        minimum_leaf=1 if fixed_eight else 8,
        shrinkage=0.25 if fixed_eight else 0.1,
        seed=seed,
    )
    model = ShapeIndexedForest(config)
    model.provenance = {
        "analysis_edge": metadata["analysis_edge"],
        "cache_metadata_sha256": sha256(cache / "metadata.json"),
        "manifest_sha256": metadata["manifest_sha256"],
        "training_capture_ids": sorted({metadata["rows"][i]["id"] for i in indices}),
        "training_sources": sorted(PERMITTED_SOURCES),
        "training_rows": len(indices),
        "coordinate_gauge": metadata["coordinate_gauge"],
        "training_geometry_groups": {
            source: len({
                metadata["rows"][i]["geometry_id"] for i in indices
                if metadata["rows"][i]["source_dataset"] == source
            })
            for source in sorted(PERMITTED_SOURCES)
        },
        "split_audit": metadata["split_audit"],
        "fixed_eight": fixed_eight,
    }
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    history = []
    final_prediction = None

    def progress(stage, prediction):
        nonlocal final_prediction

        if stage % 32 == 0 or stage == stages:
            measured = training_errors(
                prediction, targets, metadata["prepared_source_hw"]
            )
            record = {
                "stage": stage,
                **measured,
                "wall_seconds": time.perf_counter() - started,
            }
            history.append(record)
            write_json(output / "training-history.json", history)
            model.save(output / "checkpoint.npz")
            print(json.dumps(record), flush=True)

        if stage == stages:
            final_prediction = prediction

    model.fit(images, targets, progress=progress)
    replay = model.predict(images)

    if not np.array_equal(final_prediction, replay):
        raise AssertionError("Forest training and inference do not replay exactly")

    model.save(output / "model.npz")
    reloaded = ShapeIndexedForest.load(output / "model.npz")

    if not np.array_equal(replay, reloaded.predict(images)):
        raise AssertionError("Serialized forest inference does not replay exactly")

    summary = {
        "scope": "training-only node errors in the prepared frame; no native accuracy claim",
        "configuration": asdict(config),
        "provenance": model.provenance,
        "history": history,
        "final": history[-1],
        "model_sha256": sha256(output / "model.npz"),
        "training_inference_replay_exact": True,
        "serialization_replay_exact": True,
        "resources": {
            "device": "CPU; sparse tree training and inference do not require CUDA",
            "wall_seconds": time.perf_counter() - started,
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        },
    }
    write_json(output / "summary.json", summary)
    print(
        "SUMMARY",
        str(output / "summary.json"),
        sha256(output / "summary.json"),
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--manifest", required=True)
    prepare_parser.add_argument("--output", required=True)
    prepare_parser.add_argument("--repeats", type=int, default=4)
    prepare_parser.add_argument("--analysis-edge", type=int, default=320)
    prepare_parser.add_argument("--seed", type=int, default=5101)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--cache", required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--stages", type=int, default=512)
    train_parser.add_argument("--fixed-eight", action="store_true")
    train_parser.add_argument("--seed", type=int, default=5101)
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")

    if command == "prepare":
        prepare(**arguments)
    else:
        train(**arguments)


if __name__ == "__main__":
    main()
