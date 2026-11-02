import json

import numpy as np
import pytest
import torch

from oneshotscan.evaluation import cyclic_training_control as implementation
from oneshotscan.geometry.cyclic_equivariance import CyclicConfig, load_cyclic_model


@pytest.fixture
def fixed_source(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    ids = [f"doc-{index}" for index in range(4)] + [f"uv-{index}" for index in range(4)]
    images = np.full((8, 640, 640, 3), 0.9, dtype=np.float32)
    v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
    xy = 100 + 400 * np.stack((u, v), axis=-1)
    xyz = np.stack((2 * u, v, np.zeros_like(u)), axis=-1)
    arrays = {"images": images, "ids": np.asarray(ids)}

    for index in range(8):
        arrays[f"xy_{index}"] = xy
        arrays[f"xyz_{index}"] = xyz

    path = data / "fixed-compositions.npz"
    np.savez_compressed(path, **arrays)
    payload = {
        "samples": [
            {
                "id": identifier,
                "split": "train",
                "source_dataset": "doc3d" if index < 4 else "uvdoc-raw",
                "sha256": str(index),
            }
            for index, identifier in enumerate(ids)
        ]
    }
    payload["samples"].append(
        {
            "id": "heldout",
            "split": "validation",
            "source_dataset": "uvdoc-raw",
            "sha256": "v",
        }
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    monkeypatch.setattr(
        implementation, "FIXED_DATA_SHA256", implementation.file_hash(path)
    )
    monkeypatch.setattr(
        implementation, "NATIVE_MANIFEST_SHA256", implementation.file_hash(manifest)
    )
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload)
    return data, manifest, payload


def test_preparation_keeps_balanced_training_ids_and_uses_logarithmic_aspect(
    fixed_source,
):
    data, manifest, payload = fixed_source
    prepared, ids, fine, identity = implementation.prepare_fixed_data(
        data, manifest, CyclicConfig(input_edge=65, grid_edge=9)
    )
    assert prepared[0].shape == (8, 3, 65, 65)
    assert prepared[1].shape == (8, 9, 9, 2)
    torch.testing.assert_close(
        prepared[2], torch.full((8,), np.log(2), dtype=torch.float32)
    )
    assert identity["training_captures_by_source"] == {"doc3d": 4, "uvdoc-raw": 4}
    assert "heldout" not in ids


def test_changed_fixed_archive_is_rejected_before_training(fixed_source):
    data, manifest, payload = fixed_source

    with (data / "fixed-compositions.npz").open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(ValueError, match="changed"):
        implementation.load_fixed_geometry(data, manifest)


def test_training_fixture_cannot_silently_change_to_a_validation_capture(fixed_source):
    data, manifest, payload = fixed_source
    payload["samples"][0]["split"] = "validation"

    with pytest.raises(ValueError, match="training split"):
        implementation.load_fixed_geometry(data, manifest)


def test_short_capacity_lifecycle_saves_a_replayable_model_without_qualification(
    fixed_source, tmp_path
):
    data, manifest, payload = fixed_source
    output = tmp_path / "experiment"
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        summary = implementation.train(
            data, manifest, output, steps=2, device="cpu", input_edge=65, grid_edge=9
        )
    finally:
        torch.use_deterministic_algorithms(previous)

    assert summary["complete"]
    assert summary["steps"] == 2
    assert summary["captures"] == 8
    assert summary["qualifies_scanner_accuracy"] is False
    assert summary["final"]["query_analysis640_px"]["maximum"] < np.sqrt(2) * 640
    assert (output / "recovery.pt").exists()
    model = load_cyclic_model(output / "model.pt")

    with torch.inference_mode():
        prediction = model(torch.full((1, 3, 65, 65), 0.9))

    assert torch.isfinite(prediction[0]).all()
    assert torch.isfinite(prediction[1]).all()

    with pytest.raises(FileExistsError):
        implementation.train(
            data, manifest, output, steps=2, device="cpu", input_edge=65
        )
