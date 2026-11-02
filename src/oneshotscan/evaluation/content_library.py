"""Prepare a fixed-feature page-content library from permitted training RGB."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.data.joint_potential_data import load_cache, stream_hash
from oneshotscan.data.rgb_data import load_rgb_manifest
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.content_retrieval import sift_features


MANIFEST_SHA256 = "24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286"


def validate_training_rows(report, payload, manifest_sha256):
    """Retain one recorded view of every training capture, with no held-out row."""
    identity = report["identity"]
    training = {row["id"]: row for row in payload["samples"] if row["split"] == "train"}
    validation = {
        row["id"] for row in payload["samples"] if row["split"] == "validation"
    }

    if (
        not training
        or not validation
        or set(training) & validation
        or identity["manifest_sha256"] != manifest_sha256
        or set(identity["training_ids"]) != set(training)
        or set(identity["validation_ids"]) != validation
        or report["training_validation_capture_overlap"] != 0
        or {row["source_dataset"] for row in training.values()}
        != {"doc3d", "uvdoc-raw"}
    ):
        raise ValueError("Content-library training provenance or split differs")

    selected = {}

    for row, record in enumerate(report["records"]):
        entry = training.get(record["id"])

        if (
            entry is None
            or record["row"] != row
            or record["prepared_sample_sha256"] != entry["sha256"]
            or record["source_dataset"] != entry["source_dataset"]
        ):
            raise ValueError("A content-library cache row violates training provenance")

        if record["view"] == 0:
            if record["id"] in selected:
                raise ValueError("A training capture has duplicate first views")

            selected[record["id"]] = row

    if set(selected) != set(training):
        raise ValueError("The content library must retain every training capture")

    return list(selected.values()), training, validation


def template_features(image, normalized_xy, log_aspect, analysis_edge, *, budget):
    """Rectify training pixels with training labels, without retaining an RGB copy."""
    aspect = float(np.exp(log_aspect))

    if not np.isfinite(aspect) or not 0.05 < aspect < 20:
        raise ValueError("Unsupported training-page aspect ratio")

    height = max(32, round(384 / max(aspect, 1)))
    width = max(32, round(384 * min(aspect, 1)))
    sampling = sample_grid(normalized_xy, unit_lattice((height, width)))
    image_hw = np.asarray(image.shape[:2])
    sampling = (sampling * (analysis_edge - 1) + 0.5) * (
        image_hw[::-1] / analysis_edge
    ) - 0.5
    supported = (
        np.isfinite(sampling).all(axis=-1)
        & (sampling >= 0).all(axis=-1)
        & (sampling <= image_hw[::-1] - 1).all(axis=-1)
    )
    template = cv2.remap(
        image,
        sampling[..., 0].astype(np.float32),
        sampling[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    xy, descriptors = sift_features(template, maximum_edge=384, maximum_features=budget)

    if not len(xy):
        return np.empty((0, 2), dtype=np.float32), descriptors

    # Remove features whose descriptor footprint may include unsupported RGB.
    safe = cv2.erode(supported.astype(np.uint8), np.ones((25, 25), np.uint8))
    rounded = np.rint(xy).astype(int)
    selected = safe[rounded[:, 1], rounded[:, 0]] > 0
    xy, descriptors = xy[selected][:budget], descriptors[selected][:budget]
    material_uv = xy / np.array([width - 1, height - 1])
    return material_uv.astype(np.float32), descriptors


def prepare(cache, manifest, output, *, maximum_features=256):
    manifest, output = Path(manifest), Path(output)

    if type(maximum_features) is not int or not 32 <= maximum_features <= 256:
        raise ValueError("The library supports 32 to 256 features per training page")

    if output.exists() or output.is_symlink():
        raise FileExistsError("Content-library preparation requires a fresh output")

    if stream_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The fixed provenance-checked manifest changed")

    payload = load_rgb_manifest(manifest)
    report, arrays = load_cache(cache)
    selected, training, validation = validate_training_rows(
        report, payload, stream_hash(manifest)
    )
    configuration = report["identity"]["configuration"]
    grid_hw = configuration["grid_hw"]
    analysis_edge = configuration["analysis_edge"]
    descriptors, coordinates, template_indices, templates = [], [], [], []
    started = time.monotonic()
    output.mkdir()

    with (output / "records.jsonl").open("x") as journal:
        for template_index, row in enumerate(selected):
            record = report["records"][row]
            field = arrays["targets"][row].reshape(*grid_hw, 2)
            image = np.asarray(arrays["images"][row]).transpose(1, 2, 0)
            log_aspect = float(arrays["log_aspect"][row])
            material_uv, values = template_features(
                image, field, log_aspect, analysis_edge, budget=maximum_features
            )
            descriptors.append(values.astype(np.float16))
            coordinates.append(material_uv)
            template_indices.append(np.full(len(values), template_index, np.int32))
            template = {
                "id": record["id"],
                "split": "train",
                "source_dataset": record["source_dataset"],
                "cache_row": row,
                "descriptors": len(values),
                "log_aspect": log_aspect,
                "prepared_sample_sha256": record["prepared_sample_sha256"],
            }
            templates.append(template)
            journal.write(json.dumps(template) + "\n")
            journal.flush()

            if (template_index + 1) % 200 == 0:
                print(
                    json.dumps({"indexed_training_pages": template_index + 1}),
                    flush=True,
                )

    packed = {
        "descriptors": np.concatenate(descriptors),
        "material_uv": np.concatenate(coordinates),
        "template_index": np.concatenate(template_indices),
    }
    maximum_array_bytes = 192 * 1024**2
    raw_bytes = sum(array.nbytes for array in packed.values())

    if raw_bytes > maximum_array_bytes - 1024**2:
        raise ValueError("The feature library exceeds its declared storage budget")

    feature_path = output / "features.npz"
    np.savez_compressed(feature_path, **packed)

    if feature_path.stat().st_size > maximum_array_bytes:
        raise ValueError("The compressed feature library exceeded its storage budget")

    result = {
        "schema": "oneshotscan-training-content-library-v1",
        "complete": True,
        "qualifies_scanner_accuracy": False,
        "query_inputs": ["ordinary unmarked RGB photograph"],
        "uses_learned_weights": False,
        "template_policy": "first cached RGB view of each permitted training capture",
        "training_annotation_role": "library preparation only; no query annotation access",
        "validation_templates_indexed": 0,
        "training_captures": len(training),
        "validation_captures_excluded": len(validation),
        "training_captures_by_source": report["training_captures_by_source"],
        "manifest_sha256": stream_hash(manifest),
        "cache_report_sha256": stream_hash(Path(cache) / "report.json"),
        "maximum_features_per_template": maximum_features,
        "features": len(packed["descriptors"]),
        "feature_storage_bytes": feature_path.stat().st_size,
        "features_sha256": stream_hash(feature_path),
        "templates": templates,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "library.json", result)
    print("LIBRARY", output / "library.json", stream_hash(output / "library.json"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maximum-features", type=int, default=256)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
