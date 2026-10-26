import json
from pathlib import Path
import zlib

import numpy as np
import pytest

from oneshotscan.markers.benchmark import derive_benchmark_sample, import_benchmark
from oneshotscan.markers.benchmark_assets import (
    BENCHMARK_PROFILE,
    FREEZE_SCHEMA,
    FROZEN_INFERENCE,
    benchmark_plan,
    download_benchmark,
    file_sha256,
    original_capture_id,
    verify_benchmark_freeze,
    verify_downloaded_members,
)
from oneshotscan.data.io import read_manifest, write_json
from oneshotscan.geometry.grid import resize_points


PROJECT = Path(__file__).resolve().parents[1]


def metadata_fixture(tmp_path):
    index_path = PROJECT / "artifacts/quality-diagnosis/uvdoc-benchmark-index.json"
    lock_path = PROJECT / "data/uvdoc-coded-benchmark-lock.json"

    if not index_path.is_file() or not lock_path.is_file():
        pytest.skip("The metadata-only public benchmark index is not installed")

    index = tmp_path / "index.json"
    lock = tmp_path / "lock.json"
    index.write_bytes(index_path.read_bytes())
    lock.write_bytes(lock_path.read_bytes())
    return lock, index


def test_camera_identifier_is_not_a_flip_flag():
    assert original_capture_id("09_00000_1_0_0") == "09_00000_1"
    assert original_capture_id("11_00099_1_0_0") == "11_00099_1"

    for invalid in ("09_00000_1_1_0", "09_00000_2_0_0", "00_00000_1_0_0", "../escape"):
        with pytest.raises(ValueError, match="canonical"):
            original_capture_id(invalid)


def test_metadata_plan_selects_only_400_required_files(tmp_path):
    lock, index = metadata_fixture(tmp_path)
    plan = benchmark_plan(lock, index)
    modalities = {name.split("/")[1] for name in plan["members"]}

    assert len(plan["members"]) == 400
    assert len(plan["geometries"]) == 50
    assert modalities == {
        "img",
        "img_geom",
        "grid2d",
        "grid3d",
        "seg",
        "metadata_geom",
        "metadata_sample",
        "texture_sample",
    }
    assert plan["compressed_data_bytes"] == 154031764
    assert not plan["lock"]["labels_and_images_accessed"]


def test_plan_rejects_metadata_changes_flips_and_missing_arrays(tmp_path):
    lock_path, index_path = metadata_fixture(tmp_path)
    lock = json.loads(lock_path.read_text())
    index = json.loads(index_path.read_text())
    modified = {**lock, "raw_capture_id_overlap": 1}
    write_json(lock_path, modified)

    with pytest.raises(ValueError, match="inconsistent"):
        benchmark_plan(lock_path, index_path)

    write_json(lock_path, lock)
    first = next(iter(lock["geometries"]))
    lock["geometries"][first]["flip_horizontal"] = "True"
    write_json(lock_path, lock)

    with pytest.raises(ValueError, match="canonical orientation"):
        benchmark_plan(lock_path, index_path)

    lock["geometries"][first]["flip_horizontal"] = "False"
    index["members"] = [
        member
        for member in index["members"]
        if member["name"] != "UVDoc_benchmark/img/00000.png"
    ]
    write_json(index_path, index)
    lock["index_sha256"] = file_sha256(index_path)
    write_json(lock_path, lock)

    with pytest.raises(ValueError, match="Missing or oversized"):
        benchmark_plan(lock_path, index_path)


def freeze_fixture(tmp_path, lock, index):
    # Opaque numerical files test hash pinning, not model loading or training.
    assets = {}

    for name in (
        "detector.pt",
        "detector.onnx",
        "detector.int8.tflite",
        "appearance.npz",
    ):
        path = tmp_path / name
        path.write_bytes(b"numerical hash-contract fixture; not a trained artifact")
        assets[name] = file_sha256(path)

    freeze = {
        "schema": FREEZE_SCHEMA,
        "benchmark_lock_sha256": file_sha256(lock),
        "benchmark_index_sha256": file_sha256(index),
        "inference": FROZEN_INFERENCE,
        "training_sources": ["uvdoc-raw"],
        "benchmark_profile": BENCHMARK_PROFILE,
        "assets": assets,
        "project_source_sha256": {
            path.relative_to(PROJECT).as_posix(): file_sha256(path)
            for path in sorted((PROJECT / "src/oneshotscan").glob("*.py"))
        },
    }
    destination = tmp_path / "freeze.json"
    write_json(destination, freeze)
    return destination, freeze


def test_freeze_requires_unchanged_sources_artifacts_and_uvdoc_policy(tmp_path):
    lock, index = metadata_fixture(tmp_path)
    freeze_path, freeze = freeze_fixture(tmp_path, lock, index)
    verify_benchmark_freeze(freeze_path, lock, index)
    changed = {**freeze, "training_sources": ["synthetic-strip"]}
    write_json(freeze_path, changed)

    with pytest.raises(ValueError, match="UVDoc-only"):
        verify_benchmark_freeze(freeze_path, lock, index)

    write_json(freeze_path, freeze)
    changed = json.loads(freeze_path.read_text())
    changed["project_source_sha256"]["src/oneshotscan/markers/model.py"] = "changed"
    write_json(freeze_path, changed)

    with pytest.raises(ValueError, match="source differs"):
        verify_benchmark_freeze(freeze_path, lock, index)

    write_json(freeze_path, freeze)
    (tmp_path / "detector.pt").write_bytes(b"modified numeric fixture")

    with pytest.raises(ValueError, match="asset has changed"):
        verify_benchmark_freeze(freeze_path, lock, index)


def test_test_opt_in_is_required_before_files_or_network(tmp_path):
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="frozen-test opt-in"):
        download_benchmark("absent", "absent", "absent", output, budget_bytes=1)

    with pytest.raises(ValueError, match="frozen-test opt-in"):
        import_benchmark("absent", "absent", "absent", "absent", output)

    assert not output.exists()


def test_raw_member_crc_is_rechecked_before_derivation(tmp_path):
    path = tmp_path / "img/00000.png"
    path.parent.mkdir()
    data = b"numerical byte-integrity fixture; not an image or training input"
    path.write_bytes(data)
    plan = {
        "members": {
            "UVDoc_benchmark/img/00000.png": {
                "bytes": len(data),
                "crc": zlib.crc32(data) & 0xFFFFFFFF,
            }
        }
    }
    verify_downloaded_members(plan, tmp_path)
    path.write_bytes(data[:-1] + b"x")

    with pytest.raises(ValueError, match="indexed CRC"):
        verify_downloaded_members(plan, tmp_path)


def numerical_geometry():
    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    grid = np.stack((16 + 3.4 * column, 16 + 3.6 * row), axis=-1)
    xyz = np.dstack((column * 0.003, row * 0.003, np.zeros_like(column)))
    source = np.random.default_rng(17).random((360, 240, 3), dtype=np.float32)
    blank = np.full_like(source, 0.8)
    segmentation = np.ones((360, 240), dtype=bool)
    return source, blank, grid, xyz, segmentation


def test_benchmark_rendering_preserves_rgb_and_does_not_crop_labels_twice():
    appearance = PROJECT / "artifacts/quality-diagnosis/uvdoc-train-appearance-v1.npz"

    if not appearance.is_file():
        pytest.skip("The UVDoc training-only appearance artifact is not installed")

    source, blank, grid, xyz, segmentation = numerical_geometry()
    original = source.copy()
    sample, marker, visible, annotations = derive_benchmark_sample(
        "00000",
        "09_00000_1_0_0",
        {},
        source,
        blank,
        grid,
        xyz,
        segmentation,
        appearance,
    )
    rows, columns = np.array([4, 84]), np.array([3, 57])
    expected = resize_points(grid, source.shape[:2], (512, 512))

    assert marker.shape == source.shape
    assert visible.shape == segmentation.shape
    assert sample.metadata["source_dataset"] == "uvdoc-benchmark"
    assert sample.metadata["geometry_id"] == "uvdoc-raw-09-00000"
    assert not sample.metadata["source_rgb_pixels_changed"]
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(annotations["xy"], expected)
    np.testing.assert_allclose(sample.xy[[0, -1]], expected[rows, columns])


def test_renderer_rejects_unrecognized_segmentation_before_loading_appearance():
    source, blank, grid, xyz, segmentation = numerical_geometry()
    invalid = segmentation.astype(float)
    invalid[0, 0] = 2

    with pytest.raises(ValueError, match="Unexpected native benchmark"):
        derive_benchmark_sample(
            "00000",
            "09_00000_1_0_0",
            {},
            source,
            blank,
            grid,
            xyz,
            invalid,
            "absent",
        )


@pytest.mark.parametrize("split", ["train", "validation"])
def test_derived_benchmark_is_never_a_training_or_selection_source(tmp_path, split):
    manifest = tmp_path / "manifest.json"
    write_json(
        manifest,
        {
            "schema_version": 1,
            "samples": [
                {
                    "id": "00000",
                    "path": "unreadable.npz",
                    "geometry_id": "uvdoc-raw-09-00000",
                    "split": split,
                    "source_dataset": "uvdoc-benchmark",
                }
            ],
        },
    )

    with pytest.raises(ValueError, match="test-only"):
        read_manifest(manifest)
