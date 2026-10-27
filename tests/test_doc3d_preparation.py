"""Native-detail imports retain source pixels and split-safe immutable caches."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.io import savemat

import oneshotscan.data.doc3d_data as doc3d
from oneshotscan.data.doc3d_data import (
    INDEX_SCHEMA,
    index_rgb_manifests,
    merge_rgb_manifests,
    prepare_doc3d_subset,
)
from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.data.rgb_data import SCHEMA, RGBPages, file_hash, safe_path


def native_index(tmp_path, monkeypatch, *, dense_uv=False, black_background=False):
    row, column = np.mgrid[:1024, :1024]
    rgb = np.stack((column % 4 < 2, row % 4 < 2, row % 8 < 4), -1) * 0.5 + 0.3

    if black_background:
        rgb[:] = 0
        rgb[140:841, 100:901] = 0.9

    image = tmp_path / "source.png"
    write_rgb(image, rgb)
    material = np.stack(np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 9)), -1)
    backward = material * [800, 700] + [100, 140]
    savemat(tmp_path / "bm.mat", {"bm": backward})
    world_path = tmp_path / "wc.exr"
    world_path.write_bytes(b"fixture coordinate field; decoded below")
    world = np.stack((np.ones_like(row), row, column), -1).astype(np.float32)
    original_imread = cv2.imread

    def read_world(path, *arguments):
        if Path(path) == world_path:
            return world.copy()

        return original_imread(path, *arguments)

    monkeypatch.setattr("oneshotscan.data.doc3d_data.cv2.imread", read_world)
    item = {
        "id": "native-page",
        "mesh_id": "training-only-geometry",
        "split": "train",
        "image": image.name,
        "backward_map": "bm.mat",
        "world_coordinates": world_path.name,
    }

    if dense_uv:
        uv_path = tmp_path / "uv.exr"
        uv_path.write_bytes(b"fixture native dense labels; decoded below")
        item["uv"] = uv_path.name
        labels = np.stack(((column - 100) / 800, (row - 140) / 700), -1)
        visible = (column >= 100) & (column <= 900) & (row >= 140) & (row <= 840)
        monkeypatch.setattr(
            "oneshotscan.data.doc3d_data.native_uv_labels",
            lambda *args: (labels, visible, {"paper_uv_p95": 0}),
        )

    path = tmp_path / "index.json"
    write_json(
        path,
        {
            "schema": INDEX_SCHEMA,
            "source_dataset": "doc3d",
            "bm_convention": "zero-center",
            "bm_uv_domain": "zero-to-one",
            "bm_reference_hw": [1024, 1024],
            "samples": [item],
        },
    )
    return path, image, backward


@pytest.mark.parametrize("dense_uv", [False, True])
def test_native_detail_import_uses_original_rgb_and_coordinate_frame(
    tmp_path, monkeypatch, dense_uv
):
    index, image_path, backward = native_index(tmp_path, monkeypatch, dense_uv=dense_uv)
    output = tmp_path / "prepared"
    receipt = prepare_doc3d_subset(index, output, input_size=640)
    payload = json.loads((output / "manifest.json").read_text())
    entry = payload["samples"][0]
    data = RGBPages(output / "manifest.json", "train")
    sample = data.samples[0]
    expected_rgb = np.rint(
        cv2.resize(read_rgb(image_path), (640, 640), interpolation=cv2.INTER_AREA) * 255
    ).astype(np.uint8)
    np.testing.assert_array_equal(sample["rgb"], expected_rgb)
    assert data.input_hw == (640, 640)
    assert sample["visible"].shape == (640, 640)
    np.testing.assert_allclose(
        sample["xy"][0, 0], (backward[0, 0] + 0.5) * 640 / 1024 - 0.5, atol=1e-5
    )
    assert entry["split"] == "train"
    assert entry["geometry_id"] == "doc3d-training-only-geometry"
    assert entry["source_sha256"]["image"] == file_hash(image_path)
    assert receipt["accepted"] == 1
    assert receipt["rejected"] == 0

    if dense_uv:
        assert sample["material_uv"].shape == (640, 640, 2)
        assert entry["material_uv_source"] == "native dense UV EXR"
        assert np.isfinite(sample["material_uv"]).all()
        assert not sample["material_uv"][~sample["visible"]].any()


def test_native_detail_import_still_rejects_pure_black_background(
    tmp_path, monkeypatch
):
    index, _, _ = native_index(tmp_path, monkeypatch, black_background=True)
    output = tmp_path / "prepared"
    result = prepare_doc3d_subset(index, output, input_size=640)
    payload = json.loads((output / "manifest.json").read_text())
    assert result["accepted"] == 0
    assert result["rejected"] == 1
    assert payload["rejected"][0]["reason"] == "predominantly pure-black background"
    assert not list(output.rglob("*.npz"))


@pytest.mark.parametrize("size", [True, 64, 129, 1056])
def test_import_rejects_invalid_detail_frame_before_io(tmp_path, size):
    with pytest.raises(ValueError, match="multiple-of-32"):
        prepare_doc3d_subset(
            tmp_path / "missing.json", tmp_path / "output", input_size=size
        )

    assert not (tmp_path / "output").exists()


def prepared_manifest(
    root, name, *, split="train", size=640, geometry=None, family=None
):
    folder = root / name
    folder.mkdir()
    cache = folder / "page.npz"
    np.savez_compressed(
        cache,
        rgb=np.full((size, size, 3), 127, dtype=np.uint8),
        visible=np.ones((size, size), dtype=bool),
        xy=np.zeros((9, 7, 2), dtype=np.float32),
        xyz=np.zeros((9, 7, 3), dtype=np.float32),
    )
    payload = {
        "schema": SCHEMA,
        "input_hw": [size, size],
        "training_sources": ["doc3d"],
        "samples": [
            {
                "id": name,
                "geometry_id": geometry or name + "-geometry",
                "split": split,
                "source_dataset": "doc3d",
                "path": cache.name,
                "sha256": file_hash(cache),
            }
        ],
        "textures": [],
    }

    if family:
        texture = folder / "texture.png"
        write_rgb(texture, np.full((32, 32, 3), 0.9))
        payload["textures"].append(
            {
                "id": name + "-texture",
                "path": texture.name,
                "sha256": file_hash(texture),
                "split": split,
                "family": family,
            }
        )

    path = folder / "manifest.json"
    write_json(path, payload)
    return path


def test_no_copy_index_preserves_original_validation_file_and_content(tmp_path):
    first = prepared_manifest(tmp_path, "existing", split="validation")
    second = prepared_manifest(tmp_path, "expansion")
    old = json.loads(first.read_text())["samples"][0]
    path = tmp_path / "expanded.json"
    before_files = set(tmp_path.rglob("*.npz"))
    result = index_rgb_manifests([first, second], path)
    payload = json.loads(path.read_text())
    entry = next(item for item in payload["samples"] if item["split"] == "validation")
    assert result["samples"] == 2
    assert result["input_hw"] == [640, 640]
    assert entry["id"] == old["id"]
    assert entry["geometry_id"] == old["geometry_id"]
    assert entry["sha256"] == old["sha256"]
    assert safe_path(path.parent, entry["path"]) == first.parent / old["path"]
    assert set(tmp_path.rglob("*.npz")) == before_files
    assert not Path(entry["path"]).is_absolute()
    assert len(RGBPages(path, "validation")) == 1
    assert len(RGBPages(path, "train")) == 1

    with pytest.raises(FileExistsError):
        index_rgb_manifests([first, second], path)


def test_copied_merge_keeps_declared_detail_resolution(tmp_path):
    first = prepared_manifest(tmp_path, "existing")
    second = prepared_manifest(tmp_path, "expansion")
    output = tmp_path / "copied"
    merge_rgb_manifests([first, second], output)
    payload = json.loads((output / "manifest.json").read_text())
    assert payload["input_hw"] == [640, 640]
    assert len(RGBPages(output / "manifest.json", "train")) == 2


@pytest.mark.parametrize("operation", [index_rgb_manifests, merge_rgb_manifests])
@pytest.mark.parametrize("issue", ["frame", "geometry", "family", "hash", "duplicate"])
def test_combination_rejects_changed_data_and_cross_corpus_leakage(
    tmp_path, operation, issue
):
    first = prepared_manifest(
        tmp_path, "first", geometry="shared", family="shared-family"
    )
    second = prepared_manifest(
        tmp_path,
        "second",
        size=320 if issue == "frame" else 640,
        split="validation" if issue in {"geometry", "family"} else "train",
        geometry="shared" if issue == "geometry" else "second-geometry",
        family="shared-family" if issue == "family" else None,
    )

    if issue in {"hash", "duplicate"}:
        payload = json.loads(second.read_text())
        payload["samples"][0]["sha256" if issue == "hash" else "id"] = (
            "wrong-hash" if issue == "hash" else "first"
        )
        write_json(second, payload)

    output = tmp_path / "result"

    with pytest.raises(ValueError):
        operation([first, second], output)

    assert not output.exists()


def test_index_rejects_reference_outside_output_root_before_writing(tmp_path):
    first = prepared_manifest(tmp_path, "original")
    restricted = tmp_path / "narrow"
    restricted.mkdir()
    output = restricted / "manifest.json"

    with pytest.raises(ValueError, match="inside the manifest root"):
        index_rgb_manifests([first], output)

    assert not output.exists()


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_doc3d_cache_budget_is_validated_before_io(tmp_path, budget):
    with pytest.raises(ValueError, match="byte budget"):
        doc3d.prepare_doc3d_subset(
            tmp_path / "absent.json",
            tmp_path / "cache",
            max_cache_bytes=budget,
        )

    assert not (tmp_path / "cache").exists()


def test_doc3d_budget_guard_writes_only_complete_samples(tmp_path):
    arrays = {"rgb": np.arange(96, dtype=np.uint8).reshape(4, 8, 3)}
    first = tmp_path / "first.npz"
    encoded_bytes = doc3d._write_cache_sample(first, arrays, None)
    assert encoded_bytes == first.stat().st_size
    exact = tmp_path / "exact.npz"
    assert doc3d._write_cache_sample(exact, arrays, encoded_bytes) == encoded_bytes
    assert first.read_bytes() == exact.read_bytes()
    refused = tmp_path / "refused.npz"

    with pytest.raises(OSError, match="byte budget would be exceeded"):
        doc3d._write_cache_sample(refused, arrays, encoded_bytes - 1)

    assert not refused.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_doc3d_preparation_cannot_write_past_its_cache_budget(tmp_path, monkeypatch):
    index, _, _ = native_index(tmp_path, monkeypatch)
    output = tmp_path / "refused-cache"

    with pytest.raises(OSError, match="byte budget would be exceeded"):
        doc3d.prepare_doc3d_subset(index, output, input_size=640, max_cache_bytes=1)

    assert not list(output.rglob("*.npz"))
    assert not (output / "manifest.json").exists()
