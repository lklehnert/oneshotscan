import hashlib
import json

import numpy as np
import pytest

from oneshotscan.data.io import Sample, save_sample, write_json, write_rgb
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.qualification import (
    RAW_LIMITS,
    _paired_evidence,
    evaluate_uv_pair,
    summarize_drift,
    upper_limit_gate,
)


def test_raw_gate_keeps_extreme_tail_even_when_p95_and_confidence_pass():
    distances = np.concatenate((np.zeros(1000), [300.0]))
    drift = summarize_drift(distances)
    measured = {
        "coordinate_p95_px": drift["p95_px"],
        "coordinate_max_px": drift["max_px"],
        "confidence_mae": 0.01,
        "acceptance_change_rate": 0.005,
    }
    gate = upper_limit_gate(measured, RAW_LIMITS)

    assert gate["result"] == "fail"
    assert gate["checks"]["coordinate_p95_px"]
    assert not gate["checks"]["coordinate_max_px"]
    assert gate["limits"]["coordinate_max_px"] == 8.0


def test_empty_or_nonfinite_drift_cannot_pass():
    empty = summarize_drift([])

    assert empty["max_px"] is None
    assert upper_limit_gate({}, RAW_LIMITS)["result"] == "fail"

    for distances in ([np.nan], [np.inf], [-1]):
        with pytest.raises(ValueError, match="finite nonnegative"):
            summarize_drift(distances)


def paired_fixture(tmp_path):
    """Numerical schema/map fixture only; no model is fitted or optimized."""
    spec = GridSpec(2, 2)
    row, column = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    dense_xy = np.stack((64 + 48 * column, 64 + 40 * row), axis=-1)
    rows, columns = np.array([1, 7]), np.array([1, 5])
    xy = dense_xy[np.ix_(rows, columns)].reshape(-1, 2)
    entries = []
    caches = [tmp_path / "float", tmp_path / "int8"]

    for directory in caches:
        directory.mkdir()

    for number in range(2):
        identifier = f"numerical-contract-{number}"
        entry = {
            "id": identifier,
            "path": identifier + ".npz",
            "geometry_id": identifier,
            "source_dataset": "uvdoc-raw",
            "split": "validation",
        }
        entries.append(entry)
        sample = Sample(
            spec,
            np.zeros((512, 512, 3), dtype=np.float32),
            np.zeros((512, 512, 3), dtype=np.float32),
            xy,
            np.ones(4, dtype=bool),
            {
                "mode": "material",
                "marker_input": True,
                "geometry_id": identifier,
                "source_dataset": "uvdoc-raw",
                "source_image_hw": [64, 64],
                "selected_rows": rows.tolist(),
                "selected_cols": columns.tolist(),
            },
        )
        save_sample(tmp_path / entry["path"], sample)
        write_rgb(
            tmp_path / "raw/samples/rgb" / (identifier + ".png"),
            np.ones((64, 64, 3), dtype=np.float32),
        )

        for engine, directory in enumerate(caches):
            proven = np.full((9, 7), not (number == 1 and engine == 1), dtype=bool)
            np.savez_compressed(
                directory / (identifier + ".npz"),
                raw_xy=xy,
                raw_confidence=np.full(4, 0.8),
                xy=xy,
                confidence=np.ones(4),
                dense_xy=dense_xy,
                dense_confidence=np.ones((9, 7)),
                dense_reference_verified=proven,
                coarse_reference_verified=proven[np.ix_(rows, columns)].reshape(-1),
            )

    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"schema_version": 1, "samples": entries})
    evidence = {
        "summary": {
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "split": "validation",
            "pixels_at_resolution": 512,
            "inference_input": "native",
            "model_checkpoint_sha256": "model",
            "decoder_source_sha256": "graph",
            "reference_decoder_source_sha256": "reference",
            "reference_mode": "coded",
            "constrain_references": True,
            "integer_artifact_sha256": None,
        },
        "per_sample": [
            {"id": entry["id"], "native_marker_sha256": "same-pixels"}
            for entry in entries
        ],
    }

    for engine, directory in enumerate(caches):
        evidence["summary"]["integer_artifact_sha256"] = "integer" if engine else None
        write_json(directory / "metrics.json", evidence)

    return manifest, caches, entries


def test_actual_pair_audit_counts_rejection_and_masks_without_hiding_joint_zero_drift(
    tmp_path,
):
    manifest, caches, _ = paired_fixture(tmp_path)
    report = evaluate_uv_pair(
        manifest,
        tmp_path / "raw",
        *caches,
        tmp_path / "audit.json",
        output_hw=(9, 7),
    )
    hybrid = report["hybrid_system"]

    assert report["raw_detector"]["unchanged_release_gate"]["result"] == "pass"
    assert hybrid["map_drift_native_source_px"]["max_px"] == 0.0
    assert hybrid["capture_acceptance_change_rate"] == 0.5
    assert hybrid["map_valid_mask_change_rate"] == 0.5
    assert hybrid["independent_system_drift_gate"]["result"] == "fail"
    assert hybrid["referenced_coarse_mask_change_rate"] == 0.5
    assert report["per_capture"][1]["int8_rejection"]


def test_pair_rejects_different_pixels_and_non_native_evidence(tmp_path):
    manifest, caches, entries = paired_fixture(tmp_path)
    first, second = [json.loads((path / "metrics.json").read_text()) for path in caches]
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    second["per_sample"][0]["native_marker_sha256"] = "different"

    with pytest.raises(ValueError, match="identical native marker pixels"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")

    second["per_sample"][0]["native_marker_sha256"] = "same-pixels"
    second["summary"]["inference_input"] = "sample"

    with pytest.raises(ValueError, match="native-input split"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")


def test_pair_rejects_mixed_centroid_profiles_but_preserves_old_peak_evidence(tmp_path):
    manifest, caches, entries = paired_fixture(tmp_path)
    first, second = [json.loads((path / "metrics.json").read_text()) for path in caches]
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    second["summary"]["centroid_mode"] = "peaks"
    _paired_evidence(first, second, entries, manifest_hash, "validation")
    second["summary"]["centroid_mode"] = "components"

    with pytest.raises(ValueError, match="different centroid decoder profiles"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")

    first["summary"]["centroid_mode"] = "components"
    _paired_evidence(first, second, entries, manifest_hash, "validation")


def test_pair_requires_identical_direction_profiles_and_macro_source_hashes(tmp_path):
    manifest, caches, entries = paired_fixture(tmp_path)
    first, second = [json.loads((path / "metrics.json").read_text()) for path in caches]
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    second["summary"]["direction_mode"] = "neural"
    _paired_evidence(first, second, entries, manifest_hash, "validation")
    second["summary"]["direction_mode"] = "macro-tps"

    with pytest.raises(ValueError, match="different direction decoder profiles"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")

    first["summary"]["direction_mode"] = "macro-tps"

    with pytest.raises(ValueError, match="source hashes must match"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")

    first["summary"]["direction_source_sha256"] = "same-code"
    second["summary"]["direction_source_sha256"] = "different-code"

    with pytest.raises(ValueError, match="source hashes must match"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")

    second["summary"]["direction_source_sha256"] = "same-code"
    _paired_evidence(first, second, entries, manifest_hash, "validation")
