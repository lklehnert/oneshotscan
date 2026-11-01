"""Compact-cache provenance, allocation and interrupted-prefix controls."""

import json

import numpy as np
import pytest

from oneshotscan.data.joint_potential_data import load_cache, prepare
from oneshotscan.data.rgb_data import SCHEMA


def fake_manifest(path):
    payload = {
        "schema": SCHEMA,
        "training_sources": ["doc3d", "uvdoc-raw"],
        "input_hw": [64, 64],
        "samples": [
            {
                "id": "doc-training",
                "source_dataset": "doc3d",
                "split": "train",
                "geometry_id": "doc-shape",
                "path": "doc.npz",
                "sha256": "doc-receipt",
            },
            {
                "id": "uv-training",
                "source_dataset": "uvdoc-raw",
                "split": "train",
                "geometry_id": "uv-shape",
                "path": "uv.npz",
                "sha256": "uv-receipt",
            },
            {
                "id": "uv-validation",
                "source_dataset": "uvdoc-raw",
                "split": "validation",
                "geometry_id": "held-out-shape",
                "path": "held-out.npz",
                "sha256": "held-out-receipt",
            },
        ],
        "textures": [],
    }
    path.write_text(json.dumps(payload))
    return payload


class FakePages:
    def __init__(self, manifest, split, *, seed):
        payload = json.loads(manifest.read_text())
        self.entries = [
            entry for entry in payload["samples"] if entry["split"] == split
        ]
        self.input_hw = (64, 64)
        self.rng = np.random.default_rng(seed)
        v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
        self.xy = np.stack((10 + 40 * u, 10 + 40 * v), axis=-1)
        xyz = np.stack((u, v, np.zeros_like(u)), axis=-1)
        self.samples = [{"xyz": xyz.copy()} for _ in self.entries]

    def composition(self, index, *, isotropic_augmentation):
        assert isotropic_augmentation is True
        color = float(self.rng.uniform(0.3, 0.8))
        image = np.full((64, 64, 3), color, dtype=np.float32)
        return image, np.ones((64, 64)), self.xy + index


def test_cache_builder_keeps_training_ids_and_integer_npy_shapes(tmp_path, monkeypatch):
    import oneshotscan.data.joint_potential_data as implementation

    manifest = tmp_path / "manifest.json"
    fake_manifest(manifest)
    monkeypatch.setattr(implementation, "RGBPages", FakePages)
    output = tmp_path / "cache"
    report = prepare(manifest, output, image_edge=32, views=2)
    loaded, arrays = load_cache(output)
    assert loaded == report
    assert report["captures"] == 2 and report["rows"] == 4
    assert {record["id"] for record in report["records"]} == {
        "doc-training",
        "uv-training",
    }
    assert report["training_validation_capture_overlap"] == 0
    assert arrays["images"].shape == (4, 3, 32, 32)
    assert arrays["images"].dtype == np.uint8
    assert arrays["targets"].shape == (4, 825, 2)
    assert arrays["targets"].max() < 1
    assert all(not array.flags.writeable for array in arrays.values())


def test_storage_cap_fails_before_creating_output_or_loading_pixels(
    tmp_path, monkeypatch
):
    import oneshotscan.data.joint_potential_data as implementation

    manifest = tmp_path / "manifest.json"
    fake_manifest(manifest)

    def forbidden_loader(*args, **kwargs):
        raise AssertionError("The allocation cap must be checked before pixel loading")

    monkeypatch.setattr(implementation, "RGBPages", forbidden_loader)

    with pytest.raises(ValueError, match="byte budget before allocation"):
        prepare(manifest, tmp_path / "cache", image_edge=32, max_cache_bytes=1)

    assert not (tmp_path / "cache").exists()


def test_incomplete_cache_resumes_only_matching_verified_rows(tmp_path, monkeypatch):
    import oneshotscan.data.joint_potential_data as implementation

    class InterruptedPages(FakePages):
        calls = 0

        def composition(self, index, *, isotropic_augmentation):
            self.calls += 1

            if self.calls == 3:
                raise RuntimeError(
                    "intentional training-cache preparation interruption"
                )

            return super().composition(
                index, isotropic_augmentation=isotropic_augmentation
            )

    manifest = tmp_path / "manifest.json"
    fake_manifest(manifest)
    output = tmp_path / "cache"
    monkeypatch.setattr(implementation, "RGBPages", InterruptedPages)

    with pytest.raises(RuntimeError, match="intentional"):
        prepare(manifest, output, image_edge=32)

    before = (output / "rows.jsonl").read_text()
    assert len(before.splitlines()) == 2
    assert not (output / "report.json").exists()

    with pytest.raises(ValueError, match="identity differs"):
        prepare(manifest, output, image_edge=32, seed=999, resume=True)

    assert (output / "rows.jsonl").read_text() == before
    monkeypatch.setattr(implementation, "RGBPages", FakePages)
    resumed = prepare(manifest, output, image_edge=32, resume=True)
    assert resumed["rows"] == 4
    assert (output / "rows.jsonl").read_text().startswith(before)
    fresh = prepare(manifest, tmp_path / "fresh", image_edge=32)
    assert fresh["records"] == resumed["records"]

    with pytest.raises(FileExistsError, match="existing cache"):
        prepare(manifest, output, image_edge=32, resume=True)


def test_tampered_cache_data_fail_before_training(tmp_path, monkeypatch):
    import oneshotscan.data.joint_potential_data as implementation

    manifest = tmp_path / "manifest.json"
    fake_manifest(manifest)
    monkeypatch.setattr(implementation, "RGBPages", FakePages)
    output = tmp_path / "cache"
    prepare(manifest, output, image_edge=32)
    image = np.load(output / "images.npy", mmap_mode="r+", allow_pickle=False)
    image[0, 0, 0, 0] ^= 1
    image.flush()

    with pytest.raises(ValueError, match="differs from its receipt"):
        load_cache(output)
