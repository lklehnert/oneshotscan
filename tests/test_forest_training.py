"""Training split, target conventions and whole-scanner forest replay."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from oneshotscan.evaluation.forest_training import (
    CACHE_SCHEMA,
    COORDINATE_GAUGE,
    audit_splits,
    create_training_arrays,
    fixed_eight_indices,
    geometry_target,
    load_cache,
    train,
)
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.geometry.shape_forest import ShapeForestConfig, ShapeIndexedForest
from oneshotscan.pipeline.forest_scanner import ShapeForestScanner


def manifest_payload():
    entries = [
        {"id": "d", "geometry_id": "dg", "source_dataset": "doc3d", "split": "train"},
        {
            "id": "u",
            "geometry_id": "ug",
            "source_dataset": "uvdoc-raw",
            "split": "train",
        },
        {
            "id": "v",
            "geometry_id": "vg",
            "source_dataset": "uvdoc-raw",
            "split": "validation",
        },
    ]
    return {
        "samples": entries,
        "textures": [
            {"split": "train", "family": "a"},
            {"split": "validation", "family": "b"},
        ],
    }


def test_audit_keeps_both_permitted_training_sources_and_disjoint_splits():
    result = audit_splits(manifest_payload())
    assert result["training_sources"] == {"doc3d": 1, "uvdoc-raw": 1}
    assert result["capture_overlap"] == result["geometry_overlap"] == []


@pytest.mark.parametrize("leak", ["id", "geometry_id", "texture", "source"])
def test_split_audit_rejects_leakage_and_external_training_sources(leak):
    payload = manifest_payload()

    if leak in {"id", "geometry_id"}:
        payload["samples"][-1][leak] = payload["samples"][0][leak]
    elif leak == "texture":
        payload["textures"][-1]["family"] = "a"
    else:
        payload["samples"][0]["source_dataset"] = "external"

    with pytest.raises(ValueError, match="disjoint"):
        audit_splits(payload)


def test_targets_preserve_pixel_centers_material_aspect_and_all_four_sides():
    v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 7), indexing="ij")
    xy = np.stack((100 * u + 7, 80 * v + 13), axis=-1)
    xyz = np.stack((0.2 * u, 0.4 * v, np.zeros_like(u)), axis=-1)
    target = geometry_target(xy, xyz, (120, 160), (9, 13))
    decoded = target[:-1].reshape(9, 13, 2) * [160, 120] - 0.5
    vv, uu = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 13), indexing="ij")
    np.testing.assert_allclose(
        decoded, np.stack((100 * uu + 7, 80 * vv + 13), -1), atol=8e-6
    )
    assert np.exp(target[-1]) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="positive"):
        geometry_target(xy, xyz * 0, (120, 160), (9, 13))


def make_cache(path):
    path.mkdir()
    images = np.random.default_rng(53).uniform(0, 1, (8, 32, 32)).astype(np.float16)
    config = ShapeForestConfig()
    targets = np.tile(ShapeIndexedForest(config).initial, (8, 1))
    targets[:, :-1] += np.arange(8, dtype=np.float32)[:, None] * 0.001
    np.save(path / "images.npy", images)
    np.save(path / "targets.npy", targets)
    metadata = {
        "schema": CACHE_SCHEMA,
        "coordinate_gauge": COORDINATE_GAUGE,
        "split": "train",
        "analysis_edge": 32,
        "grid_hw": [89, 61],
        "prepared_source_hw": [640, 640],
        "manifest_sha256": "synthetic-test",
        "split_audit": {},
        "images_sha256": hashlib.sha256((path / "images.npy").read_bytes()).hexdigest(),
        "targets_sha256": hashlib.sha256(
            (path / "targets.npy").read_bytes()
        ).hexdigest(),
        "rows": [
            {
                "id": f"capture-{index}",
                "geometry_id": f"geometry-{index}",
                "source_dataset": "doc3d" if index < 4 else "uvdoc-raw",
                "composition_index": 0,
            }
            for index in range(8)
        ],
    }
    (path / "metadata.json").write_text(json.dumps(metadata))
    return metadata


def test_prepared_memmaps_have_readable_headers_with_numpy_dimensions(tmp_path):
    images, targets = create_training_arrays(
        tmp_path, np.int64(2), np.int64(32), (np.int64(9), np.int64(7))
    )
    images[:] = 0.5
    targets[:] = 0.25
    images.flush()
    targets.flush()
    del images, targets

    restored_images = np.load(tmp_path / "images.npy", allow_pickle=False)
    restored_targets = np.load(tmp_path / "targets.npy", allow_pickle=False)
    assert restored_images.shape == (2, 32, 32)
    assert restored_targets.shape == (2, 127)
    np.testing.assert_array_equal(restored_images, 0.5)
    np.testing.assert_array_equal(restored_targets, 0.25)


def test_fixed_capacity_selection_is_balanced_unique_and_seeded(tmp_path):
    metadata = make_cache(tmp_path / "cache")
    rows = metadata["rows"]
    first = fixed_eight_indices(rows, 9)
    np.testing.assert_array_equal(first, fixed_eight_indices(rows, 9))
    assert len(set(first.tolist())) == 8
    assert sum(rows[index]["source_dataset"] == "doc3d" for index in first) == 4

    with pytest.raises(ValueError, match="four captures"):
        fixed_eight_indices(rows[:7], 9)


def test_cache_rejects_missing_or_changed_coordinate_gauge(tmp_path):
    path = tmp_path / "cache"
    metadata = make_cache(path)

    for gauge in (None, "different-gauge"):
        metadata["coordinate_gauge"] = gauge
        (path / "metadata.json").write_text(json.dumps(metadata))

        with pytest.raises(ValueError, match="identity or split has changed"):
            load_cache(path)


def test_cache_checks_recorded_array_hashes_before_training(tmp_path):
    path = tmp_path / "cache"
    make_cache(path)
    images, targets, metadata = load_cache(path)
    assert images.shape == (8, 32, 32)
    assert targets.shape == (8, 10859)
    assert metadata["split"] == "train"

    with (path / "images.npy").open("ab") as stream:
        stream.write(b"tampered")

    with pytest.raises(ValueError, match="changed"):
        load_cache(path)


def test_real_pipeline_saves_replayable_model_and_rgb_only_scanner(tmp_path):
    path = tmp_path / "cache"
    make_cache(path)
    output = tmp_path / "trial"
    result = train(path, output, stages=4, seed=71)
    assert result["training_inference_replay_exact"] is True
    assert result["serialization_replay_exact"] is True
    assert (output / "summary.json").is_file()
    scanner = ShapeForestScanner(output / "model.npz", maximum_output_edge=256)
    photo = np.full((180, 240, 3), 0.8, dtype=np.float32)
    scan = scanner.scan(photo)
    replay = resample_bilinear_tiled(photo, scan["restoration"].backward)
    np.testing.assert_array_equal(replay.image, scan["restoration"].result.image)
    np.testing.assert_array_equal(replay.valid, scan["restoration"].result.valid)
    assert scan["grid"]["xy"].shape == (89, 61, 2)
    assert scan["diagnostics"]["timing_ms"]["geometry_total"] >= 0
    assert scan["diagnostics"]["boundary_refitting_applied"] is False
    assert scanner.model_hashes["forest"] == result["model_sha256"]
    assert scanner.receipt["neural_network"] is False


def test_scanner_rejects_partial_or_unconfigured_model(tmp_path):
    model = ShapeIndexedForest(ShapeForestConfig(stages=2))
    path = tmp_path / "partial.npz"
    model.save(path)

    with pytest.raises(ValueError, match="complete"):
        ShapeForestScanner(path)
