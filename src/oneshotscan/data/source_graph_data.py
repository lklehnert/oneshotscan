"""Provenance-checked training graphs reusing the existing RGB cache."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.joint_potential_data import load_cache, stream_hash
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.source_graph import SourceGraphConfig
from oneshotscan.geometry.source_regions import (
    TriangleTransfer,
    edge_coordinates,
    source_overview,
    source_regions,
)


SCHEMA = "oneshotscan-source-graph-training-data-v1"


def selected_rows(records, *, fixed_eight=False, views=1, seed=27241):
    if type(views) is not int or views < 1:
        raise ValueError("The number of reused views must be a positive integer")

    eligible = [record for record in records if record["view"] < views]
    sources = {record["source_dataset"] for record in eligible}

    if sources != {"doc3d", "uvdoc-raw"}:
        raise ValueError("Both authorized training sources must be represented")

    if not fixed_eight:
        return eligible

    rng = np.random.default_rng(seed)
    selected = []

    for source in sorted(sources):
        identifiers = sorted(
            {record["id"] for record in eligible if record["source_dataset"] == source}
        )

        if len(identifiers) < 4:
            raise ValueError("The capacity control requires four captures per source")

        chosen = set(rng.choice(identifiers, 4, replace=False))
        selected.extend(
            record
            for record in eligible
            if record["source_dataset"] == source
            and record["id"] in chosen
            and record["view"] == 0
        )

    if len(selected) != 8 or len({record["id"] for record in selected}) != 8:
        raise ValueError("The training control must contain eight distinct captures")

    return sorted(selected, key=lambda record: record["row"])


def graph_arrays(image, xy, photo_hw, log_aspect, configuration):
    regions = source_regions(
        image,
        region_size=configuration.region_size,
        neighbor_count=configuration.neighbor_count,
    )
    material = unit_lattice(xy.shape[:2])
    reference = edge_coordinates(xy, photo_hw)
    faces = GridSpec(*xy.shape[:2]).triangles()
    transfer = TriangleTransfer(
        reference.reshape(-1, 2), material.reshape(-1, 2), faces
    )
    labels, foreground = transfer(regions.points, extrapolate=True)
    labels[~foreground] = np.clip(labels[~foreground], -2, 3)

    if len(regions.points) >= 65536:
        raise ValueError("The compact graph index format cannot hold these regions")

    return {
        "points": regions.points,
        "attributes": regions.attributes,
        "neighbors": regions.neighbors.astype(np.uint16),
        "faces": regions.faces.astype(np.uint16),
        "uv": labels.astype(np.float32),
        "foreground": foreground,
        "reference_xy": reference.astype(np.float32),
        "log_aspect": np.array(log_aspect, dtype=np.float32),
    }


def replay_composition(pages, entry_index, row, cache_report, cached_arrays):
    seed = cache_report["identity"]["seed"]
    pages.rng = np.random.default_rng(seed + 7919 * row["row"])
    photo, _, xy = pages.composition(entry_index, isotropic_augmentation=True)
    xyz = pages.samples[entry_index]["xyz"]
    actual_hash = hashlib.sha256(photo.tobytes()).hexdigest()

    if actual_hash != row["composed_analysis_rgb_sha256"]:
        raise ValueError("The training composition differs from its original cache")

    encoded = np.rint(source_overview(photo) * 255).astype(np.uint8)
    cached = np.asarray(cached_arrays["images"][row["row"]]).transpose(1, 2, 0)

    if not np.array_equal(encoded, cached):
        raise ValueError("Replayed image pixels differ from the reused RGB row")

    canonical, aspect = canonical_target(xy, xyz)

    # Reproduce the historical coarse cache only for compatibility verification.
    # Graph labels below retain the full annotation lattice and its exact edges.
    coarse = cv2.resize(canonical, (25, 33), interpolation=cv2.INTER_LINEAR)
    coarse = coarse.astype(np.float32)
    coarse /= np.array([photo.shape[1] - 1, photo.shape[0] - 1])
    expected = cached_arrays["targets"][row["row"]].reshape(33, 25, 2)

    if not np.allclose(coarse, expected, atol=1e-7, rtol=1e-6):
        raise ValueError("Fine annotations disagree with the cached coarse target")

    log_aspect = float(np.log(aspect))

    if not np.isclose(log_aspect, cached_arrays["log_aspect"][row["row"]], atol=1e-6):
        raise ValueError("The replayed material aspect differs from the cache")

    return encoded, canonical, photo.shape[:2], log_aspect


def prepare(
    cache,
    manifest,
    output,
    *,
    fixed_eight=False,
    views=1,
    seed=27241,
    max_bytes=1_000_000_000,
):
    cache, manifest, output = Path(cache), Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Inspect existing source-graph data before rerun")

    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("A positive integer storage cap is required")

    report, arrays = load_cache(cache)

    if stream_hash(manifest) != report["identity"]["manifest_sha256"]:
        raise ValueError("The source manifest differs from the reused RGB cache")

    if report["training_validation_capture_overlap"] != 0:
        raise ValueError("Training and development captures overlap")

    configuration = SourceGraphConfig()

    if report["identity"]["configuration"]["image_edge"] != configuration.image_edge:
        raise ValueError("The reusable RGB cache has an incompatible image size")

    package = Path(__file__).resolve().parents[1]
    current_rgb_source = stream_hash(package / "data/rgb_data.py")

    if current_rgb_source != report["identity"]["sources"]["data/rgb_data.py"]:
        raise ValueError("The composition implementation changed since caching")

    chosen = selected_rows(
        report["records"], fixed_eight=fixed_eight, views=views, seed=seed
    )
    pages = RGBPages(manifest, "train", seed=report["identity"]["seed"])
    by_id = {entry["id"]: index for index, entry in enumerate(pages.entries)}
    development = {
        entry["id"]
        for entry in json.loads(manifest.read_text())["samples"]
        if entry["split"] == "validation"
    }

    if development & {record["id"] for record in chosen}:
        raise ValueError("A selected training capture belongs to development")

    identity = {
        "schema": SCHEMA,
        "rgb_cache": {
            "path": str(cache.resolve()),
            "report_sha256": stream_hash(cache / "report.json"),
        },
        "manifest_sha256": stream_hash(manifest),
        "configuration": configuration.to_dict(),
        "fixed_eight": bool(fixed_eight),
        "selection_seed": seed,
        "reused_views_per_capture": views,
        "selection_unit": "distinct capture IDs; no geometry-group claim",
        "coordinate_convention": "edge-normalized source axes with half-pixel centers",
        "outside_target_extension": "nearest-triangle affine UV, clipped to [-2, 3]",
        "source_sha256": {
            name: stream_hash(package / name)
            for name in (
                "data/source_graph_data.py",
                "geometry/source_regions.py",
                "data/rgb_data.py",
                "data/fixed_training.py",
            )
        },
        "selected_rows": [record["row"] for record in chosen],
    }
    output.mkdir(parents=True)
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    records = []
    storage = 0
    started = time.monotonic()
    cv2.setNumThreads(2)

    with (output / "records.jsonl").open("x") as journal:
        for position, original in enumerate(chosen):
            image, xy, photo_hw, log_aspect = replay_composition(
                pages, by_id[original["id"]], original, report, arrays
            )
            graph = graph_arrays(image, xy, photo_hw, log_aspect, configuration)
            path = output / f"graph-{original['row']:05d}.npz"
            estimated = sum(value.nbytes for value in graph.values()) + 16_384

            if storage + estimated > max_bytes:
                raise ValueError("The graph cache would exceed its storage cap")

            np.savez_compressed(path, **graph)
            storage += path.stat().st_size
            record = {
                **original,
                "graph": {"path": path.name, "sha256": stream_hash(path)},
                "nodes": len(graph["points"]),
                "foreground_node_fraction": float(graph["foreground"].mean()),
                "fine_reference_hw": list(graph["reference_xy"].shape[:2]),
            }
            records.append(record)
            journal.write(json.dumps(record) + "\n")
            journal.flush()

            if (position + 1) % 50 == 0 or position + 1 == len(chosen):
                print(
                    json.dumps({"prepared_graphs": position + 1, "total": len(chosen)}),
                    flush=True,
                )

    sources = identity["source_sha256"]
    assert sources == {name: stream_hash(package / name) for name in sources}
    summary = {
        "identity": identity,
        "complete": True,
        "scope": "training-only RGB source graphs and fine annotation targets",
        "qualifies_scanner_accuracy": False,
        "training_captures": len({record["id"] for record in records}),
        "rows": len(records),
        "records": records,
        "training_captures_by_source": {
            source: len(
                {
                    record["id"]
                    for record in records
                    if record["source_dataset"] == source
                }
            )
            for source in ("doc3d", "uvdoc-raw")
        },
        "training_validation_capture_overlap": 0,
        "fine_geometry_replayed_from_original_compositions": True,
        "reused_rgb_rows_bit_exact": True,
        "storage_bytes": storage,
        "resources": {"wall_seconds": time.monotonic() - started},
    }
    path = output / "report.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("REPORT", path, stream_hash(path))
    return summary


def load_training_data(output):
    output = Path(output)
    report = json.loads((output / "report.json").read_text())

    if not report["complete"] or report["identity"]["schema"] != SCHEMA:
        raise ValueError("Incomplete or unknown source-graph training data")

    cache = Path(report["identity"]["rgb_cache"]["path"])

    if (
        stream_hash(cache / "report.json")
        != report["identity"]["rgb_cache"]["report_sha256"]
    ):
        raise ValueError("The reused RGB cache report changed")

    _, arrays = load_cache(cache)

    for record in report["records"]:
        relative = record["graph"]["path"]

        if Path(relative).name != relative or not relative.endswith(".npz"):
            raise ValueError("Graph archives must be local named files")

        if stream_hash(output / relative) != record["graph"]["sha256"]:
            raise ValueError("A prepared graph differs from its receipt")

    return report, arrays["images"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixed-eight", action="store_true")
    parser.add_argument("--views", type=int, default=1)
    parser.add_argument("--seed", type=int, default=27241)
    parser.add_argument("--max-bytes", type=int, default=1_000_000_000)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
