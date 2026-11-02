"""Native training input and annotation-floor audit for information retention."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path
from oneshotscan.data.training_policy import audit_training_backgrounds
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.grid import resize_points


MANIFEST_SHA256 = "24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286"
SOURCE_INDEX_SHA256 = "2ca1a9f3d9b93b271eaffcc6cbcdf764bea7a88c6ce0c341f2cef7027488e629"
LEGACY_FIXED_IDS = (
    "doc3d-996_5-vc_Page_001-tMJ0001",
    "doc3d-998_2-vc_Page_007-gaI0001",
    "doc3d-9_6-vc_Page_002-YT40001",
    "doc3d-9_8-vc_Page_039-jJr0001",
    "00_00000_1",
    "00_00001_1",
    "00_00002_1",
    "00_00003_1",
)


def policy_summary(audit):
    encoded_ids = json.dumps(audit["eligible_capture_ids"], separators=(",", ":"))
    return {
        "selected_captures": len(audit["selected_capture_ids"]),
        "eligible_counts_by_source": audit["eligible_counts_by_source"],
        "eligible_capture_ids_sha256": hashlib.sha256(encoded_ids.encode()).hexdigest(),
        "blocked_captures": audit["blocked_captures"],
        "maximum_black_background_fraction_exclusive": audit[
            "maximum_black_background_fraction_exclusive"
        ],
        "compliant": audit["compliant"],
        "manifest_mutated": False,
        "split_assignments_changed": False,
    }


def select_native_inputs(payload, source_index):
    raw_entries = source_index["samples"]
    indexed = {entry["id"]: entry for entry in raw_entries}

    if len(indexed) != len(raw_entries):
        raise ValueError("The expanded source index contains duplicate captures")

    policy = audit_training_backgrounds(payload)
    allowed = set(policy["eligible_capture_ids"])
    doc, uv = [], []

    for entry in payload["samples"]:
        if entry["id"] not in allowed:
            continue

        if entry["source_dataset"] == "doc3d":
            raw = indexed.get(entry["id"].removeprefix("doc3d-"))

            if raw is not None:
                if (
                    raw["split"] != "train"
                    or raw["source_sha256"]["img"] != entry["source_sha256"]["image"]
                ):
                    raise ValueError(
                        "Expanded native RGB differs from the training entry"
                    )

                doc.append((entry, raw))
        else:
            uv.append((entry, None))

    if len(doc) < 4 or len(uv) < 4:
        raise ValueError(
            "Four nonblack expanded Doc3D and four UVDoc inputs are required"
        )

    selected = doc[:4] + uv[:4]
    selected_policy = audit_training_backgrounds(
        payload, [entry["id"] for entry, _ in selected]
    )

    if not selected_policy["compliant"]:
        raise ValueError("Selected native inputs failed the strict background policy")

    return selected, policy, selected_policy


def error_summary(error):
    return {
        "median": float(np.median(error)),
        "p95": float(np.quantile(error, 0.95)),
        "maximum": float(np.max(error)),
    }


def audit_native_information(manifest, source_index, native_uv_root, output):
    manifest, source_index = Path(manifest), Path(source_index)
    native_uv_root, output = Path(native_uv_root), Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError(
            "The native input audit requires a fresh output directory"
        )

    if (
        file_hash(manifest) != MANIFEST_SHA256
        or file_hash(source_index) != SOURCE_INDEX_SHA256
    ):
        raise ValueError(
            "The verified native manifest or expanded source index changed"
        )

    payload = load_rgb_manifest(manifest)
    raw_index = json.loads(source_index.read_text())
    selected, whole_policy, selected_policy = select_native_inputs(payload, raw_index)
    legacy_policy = audit_training_backgrounds(payload, list(LEGACY_FIXED_IDS))
    np.testing.assert_allclose(
        resize_points(np.array([[[10.0, 20.0]]]), (640, 640), (1920, 1080)),
        [[[17.21875, 61.0]]],
    )
    records, pooled = [], []
    dense_queries = unit_lattice((177, 121))
    coarse_queries = unit_lattice((33, 33))

    for entry, raw in selected:
        if raw is None:
            path = safe_path(native_uv_root, entry["id"] + ".png")
            expected = entry["source_rgb_sha256"]
        else:
            path = safe_path(source_index.parent, raw["image"])
            expected = entry["source_sha256"]["image"]

        if file_hash(path) != expected:
            raise ValueError("Selected native RGB differs from its training source")

        with Image.open(path) as image:
            source_hw = (image.height, image.width)

        if list(source_hw) != entry["native_rgb_hw"]:
            raise ValueError("Selected native RGB dimensions changed")

        prepared_path = safe_path(manifest.parent, entry["path"])

        if file_hash(prepared_path) != entry["sha256"]:
            raise ValueError("Selected prepared geometry changed")

        with np.load(prepared_path, allow_pickle=False) as arrays:
            native_xy = resize_points(arrays["xy"], payload["input_hw"], source_hw)
            target, aspect = canonical_target(native_xy, arrays["xyz"])

        np.testing.assert_array_equal(
            np.sort(target.reshape(-1, 2), axis=0),
            np.sort(native_xy.reshape(-1, 2), axis=0),
        )

        if not np.isfinite(target).all() or target.max() <= 2:
            raise ValueError(
                "The representation audit requires pixel-coordinate arrays"
            )

        encoded = (target + 0.5) / np.asarray(source_hw[::-1])
        np.testing.assert_allclose(
            encoded * np.asarray(source_hw[::-1]) - 0.5, target, atol=1e-10, rtol=0
        )
        approximation = sample_grid(target, coarse_queries)
        error = np.linalg.norm(
            sample_grid(approximation, dense_queries)
            - sample_grid(target, dense_queries),
            axis=-1,
        )
        pooled.extend(error.ravel())
        records.append(
            {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "source_rgb_sha256": expected,
                "source_rgb_hw": list(source_hw),
                "prepared_sample_sha256": entry["sha256"],
                "black_background_fraction": entry.get("black_background_fraction"),
                "native_xy_bounds_px": {
                    "minimum": target.min(axis=(0, 1)).tolist(),
                    "maximum": target.max(axis=(0, 1)).tolist(),
                },
                "grid33_annotation_floor_source_px": error_summary(error),
                "aspect": float(aspect),
            }
        )

    textures = []
    training_textures = sorted(
        (entry for entry in payload["textures"] if entry["split"] == "train"),
        key=lambda entry: entry["name"],
    )[:4]

    if len(training_textures) != 4:
        raise ValueError("Four verified training textures are required")

    for entry in training_textures:
        if file_hash(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("A selected training texture changed")

        textures.append(
            {key: entry[key] for key in ("name", "sha256", "family", "split")}
        )

    report = {
        "schema": "oneshotscan-native-information-input-audit-v2",
        "complete": True,
        "qualifies_scanner_accuracy": False,
        "manifest_sha256": MANIFEST_SHA256,
        "source_index_sha256": SOURCE_INDEX_SHA256,
        "training_captures": records,
        "training_textures": textures,
        "whole_training_background_policy": policy_summary(whole_policy),
        "legacy_fixed_eight_background_policy": policy_summary(legacy_policy),
        "selected_background_policy": selected_policy,
        "coordinate_units": "native source-photo pixel centers; canonicalization only reorders XY",
        "unit_checks": [
            "known 640-to-1920x1080 point conversion",
            "canonicalization preserves every native XY value",
            "pixel-extent encode/decode round trip",
        ],
        "grid33_annotation_floor_source_px": error_summary(pooled),
        "native_rgb_loaded_for_model": False,
        "model_trained": False,
        "annotation_role": "representation audit only",
        "source_sha256": file_hash(Path(__file__)),
    }
    output.mkdir()
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-index", type=Path, required=True)
    parser.add_argument("--native-uv-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    audit_native_information(**vars(arguments))


if __name__ == "__main__":
    main()
