"""Higher encoder resolution must receive original pixels, with fixed splits."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from oneshotscan.data.detail_rgb import (
    grid_material_labels,
    prepare_detail_corpus,
    resize_dense_labels,
)
from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.rgb_data import (
    RGBPages,
    SCHEMA,
    file_hash,
    load_rgb_manifest,
)
from oneshotscan.geometry.grid import GridSpec, resize_points


def corpus(tmp_path):
    native_root = tmp_path / "native"
    native_root.mkdir()
    row, column = np.mgrid[:640, :640]
    native = np.stack((column % 4 < 2, row % 4 < 2, row % 8 < 4), -1) * 0.5 + 0.3
    raw = native_root / "page.png"
    write_rgb(raw, native)
    spec = GridSpec(9, 7)
    native_xy = (spec.uv() * 439 + 100).reshape(9, 7, 2)
    xy = resize_points(native_xy, (640, 640), (320, 320)).astype(np.float32)
    uv, visible = grid_material_labels(xy, (320, 320))
    cache = tmp_path / "page.npz"
    blank = np.rint(cv2.resize(native, (320, 320), interpolation=cv2.INTER_AREA) * 255)
    np.savez_compressed(
        cache,
        blank=blank.astype(np.uint8),
        material_uv=np.nan_to_num(uv).astype(np.float32),
        visible=visible,
        xy=xy,
        xyz=np.concatenate((spec.uv(), np.zeros((spec.count, 1))), -1).reshape(9, 7, 3),
    )
    texture = tmp_path / "texture.png"
    write_rgb(texture, np.ones((48, 32, 3)) * 0.9)
    manifest = tmp_path / "manifest.json"
    write_json(
        manifest,
        {
            "schema": SCHEMA,
            "input_hw": [320, 320],
            "training_sources": ["uvdoc-raw"],
            "samples": [
                {
                    "id": "page",
                    "split": "train",
                    "geometry_id": "training-geometry",
                    "source_dataset": "uvdoc-raw",
                    "path": cache.name,
                    "sha256": file_hash(cache),
                    "source_rgb_sha256": file_hash(raw),
                }
            ],
            "textures": [
                {
                    "id": "texture",
                    "path": texture.name,
                    "sha256": file_hash(texture),
                    "split": "train",
                    "family": "training-only",
                }
            ],
        },
    )
    return manifest, native_root, native, native_xy


def test_detail_cache_reads_native_pixels_preserves_split_and_grid(tmp_path):
    manifest, native_root, native, xy = corpus(tmp_path)
    output = tmp_path / "detail"
    result = prepare_detail_corpus(manifest, output, native_root, [])
    payload = load_rgb_manifest(output / "manifest.json")
    entry = payload["samples"][0]
    original = load_rgb_manifest(manifest)["samples"][0]

    for key in ("id", "split", "geometry_id", "source_rgb_sha256"):
        assert entry[key] == original[key]

    assert result["input_hw"] == [640, 640]
    assert entry["native_rgb_hw"] == [640, 640]
    assert entry["image_pixels_from_original_capture"]
    assert result["cache_bytes"] == sum(p.stat().st_size for p in output.rglob("*.npz"))
    cached = RGBPages(output / "manifest.json", "train")
    assert cached.input_hw == (640, 640)
    np.testing.assert_array_equal(cached.samples[0]["blank"], np.rint(native * 255))
    np.testing.assert_allclose(cached.samples[0]["xy"], xy, atol=4e-5)

    with np.load(manifest.parent / original["path"], allow_pickle=False) as low:
        enlarged = cv2.resize(low["blank"], (640, 640), interpolation=cv2.INTER_LINEAR)

    difference = np.abs(cached.samples[0]["blank"].astype(float) - enlarged)
    assert difference.mean() > 20
    assert payload["textures"][0]["path"] == str((tmp_path / "texture.png").resolve())


def test_detail_cache_checks_source_hash_and_budget_before_writing_pixels(tmp_path):
    manifest, native_root, _, _ = corpus(tmp_path)
    output = tmp_path / "budget"

    with pytest.raises(ValueError, match="byte budget"):
        prepare_detail_corpus(manifest, output, native_root, [], max_cache_bytes=1)

    assert not list(output.rglob("*.npz"))
    assert not (output / "manifest.json").exists()
    write_rgb(native_root / "page.png", np.zeros((640, 640, 3)))

    with pytest.raises(ValueError, match="provenance"):
        prepare_detail_corpus(manifest, tmp_path / "changed", native_root, [])

    assert not list((tmp_path / "changed").rglob("*.npz"))


def test_doc3d_detail_refreshes_the_rgb_field_used_by_composition(tmp_path):
    from oneshotscan.data.detail_rgb import rebuild_sample
    from oneshotscan.data.io import read_rgb

    manifest, native_root, _, _ = corpus(tmp_path)
    payload = json.loads(manifest.read_text())
    entry = payload["samples"][0].copy()

    with np.load(manifest.parent / entry["path"], allow_pickle=False) as arrays:
        original = {name: arrays[name].copy() for name in arrays.files}

    original["rgb"] = original["blank"].copy()
    entry["source_dataset"] = "doc3d"
    entry["source_sha256"] = {"image": entry.pop("source_rgb_sha256")}
    sources = {entry["id"]: (native_root, {}, {"image": "page.png"})}
    rebuilt, receipt = rebuild_sample(
        entry, original, (320, 320), (640, 640), native_root, sources
    )
    expected = np.rint(
        cv2.resize(
            read_rgb(native_root / "page.png"),
            (640, 640),
            interpolation=cv2.INTER_AREA,
        )
        * 255
    ).astype(np.uint8)
    np.testing.assert_array_equal(rebuilt["rgb"], rebuilt["blank"])
    np.testing.assert_array_equal(rebuilt["rgb"], expected)
    assert rebuilt["rgb"].shape == (640, 640, 3)
    assert original["rgb"].shape == (320, 320, 3)
    assert receipt["image_pixels_from_original_capture"]

    output = tmp_path / "doc3d-ready"
    output.mkdir()
    cache = output / "page.npz"
    np.savez_compressed(cache, **rebuilt)
    entry.update(path=cache.name, sha256=file_hash(cache))
    ready_manifest = output / "manifest.json"
    write_json(
        ready_manifest,
        {
            "schema": SCHEMA,
            "input_hw": [640, 640],
            "training_sources": ["doc3d"],
            "samples": [entry],
            "textures": [],
        },
    )
    dataset = RGBPages(ready_manifest, entry["split"])
    image, mask, _, reference, geometry = dataset.composition(
        0, return_reference=True, return_geometry=True
    )
    assert image.shape == (640, 640, 3)
    assert mask.shape == (640, 640)
    assert geometry["material_uv"].shape == (640, 640, 2)
    assert geometry["support"].shape == (640, 640)
    assert reference is None


@pytest.mark.parametrize("source_dataset", ["doc3d", "uvdoc-raw"])
def test_composition_rejects_stale_rgb_before_training(tmp_path, source_dataset):
    manifest, _, _, _ = corpus(tmp_path)
    payload = json.loads(manifest.read_text())
    entry = payload["samples"][0]
    cache = manifest.parent / entry["path"]

    with np.load(cache, allow_pickle=False) as arrays:
        fields = {name: arrays[name].copy() for name in arrays.files}

    pixel_key = "rgb" if source_dataset == "doc3d" else "blank"
    fields[pixel_key] = cv2.resize(fields["blank"], (160, 160))
    entry["source_dataset"] = source_dataset
    payload["training_sources"] = [source_dataset]
    np.savez_compressed(cache, **fields)
    entry["sha256"] = file_hash(cache)
    write_json(manifest, payload)

    with pytest.raises(ValueError, match="declared image frame"):
        RGBPages(manifest, entry["split"])


def test_dense_detail_resize_keeps_missing_labels_out_of_valid_support():
    material = np.ones((8, 8, 2), dtype=np.float32) * [0.2, 0.6]
    visible = np.ones((8, 8), dtype=bool)
    visible[:4] = False
    material[~visible] = np.nan
    resized, support = resize_dense_labels(material, visible, (32, 32))
    assert np.isfinite(resized).all()
    assert support.any()
    assert not support[:14].any()
    np.testing.assert_allclose(
        resized[support], np.broadcast_to([0.2, 0.6], resized[support].shape)
    )


@pytest.mark.parametrize("option", [True, 0, 1200, 320.0])
def test_detail_size_validation_precedes_output_creation(tmp_path, option):
    output = tmp_path / "invalid"

    with pytest.raises(ValueError, match="size"):
        prepare_detail_corpus(
            Path("unused"), output, Path("unused"), [], input_size=option
        )

    assert not output.exists()
