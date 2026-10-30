import copy
import json

import numpy as np
from PIL import Image
import pytest


torch = pytest.importorskip("torch")

from oneshotscan.data.rgb_data import SCHEMA, file_hash
from oneshotscan.geometry import metric_training
from oneshotscan.geometry.metric_training import (
    BalancedMetricSampler,
    train_metric_estimator,
)


def training_manifest(tmp_path):
    y, x = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 1, 32), indexing="ij")
    material = np.stack((x, y), axis=-1).astype(np.float32)
    node_y, node_x = np.meshgrid(
        np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij"
    )
    nodes = np.stack((node_x, node_y), axis=-1).astype(np.float32)
    xyz = np.concatenate((nodes * [0.7, 1], np.zeros((9, 7, 1))), axis=-1)
    entries = []

    for index, source in enumerate(("doc3d", "uvdoc-raw", "uvdoc-raw")):
        arrays = {
            "visible": np.ones((32, 32), dtype=bool),
            "material_uv": material,
            "xy": nodes * 31,
            "xyz": xyz.astype(np.float32),
            "rgb" if source == "doc3d" else "blank": np.full(
                (32, 32, 3), 220, dtype=np.uint8
            ),
        }
        path = tmp_path / f"capture-{index}.npz"
        np.savez_compressed(path, **arrays)
        entries.append(
            {
                "id": f"capture-{index}",
                "geometry_id": f"geometry-{index}",
                "source_dataset": source,
                "split": "validation" if index == 2 else "train",
                "path": path.name,
                "sha256": file_hash(path),
            }
        )

    texture = np.full((48, 48, 3), 245, dtype=np.uint8)
    texture[6:42:5, 5:43] = 20
    texture_path = tmp_path / "training-texture.png"
    Image.fromarray(texture).save(texture_path)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "input_hw": [32, 32],
                "samples": entries,
                "training_sources": ["doc3d", "uvdoc-raw"],
                "textures": [
                    {
                        "path": str(texture_path),
                        "sha256": file_hash(texture_path),
                        "family": "training-only-texture",
                        "split": "train",
                    }
                ],
            }
        )
    )
    return path


def train_arguments(manifest, output):
    return {
        "manifest": manifest,
        "output": output,
        "steps": 3,
        "batch_size": 2,
        "input_size": 32,
        "base_channels": 8,
        "learning_rate": 0.0003,
        "checkpoint_every": 1,
        "device": "cpu",
        "seed": 1129,
    }


def test_metric_sampler_covers_both_sources_and_replays_state():
    entries = [
        {"source_dataset": source}
        for source in ("doc3d", "doc3d", "uvdoc-raw", "uvdoc-raw")
    ]
    first = BalancedMetricSampler(entries, 1133)
    indices = first.sample(4)
    assert set(indices) == set(range(4))
    state = copy.deepcopy(first.state())
    second = BalancedMetricSampler(entries, 19)
    second.restore(state)
    assert first.sample(13) == second.sample(13)


def test_small_fixed_metric_training_has_explicit_nonqualifying_scope(tmp_path):
    manifest = training_manifest(tmp_path)
    output = tmp_path / "fixed"
    arguments = train_arguments(manifest, output)
    arguments["fixed_per_source"] = 1
    summary = train_metric_estimator(**arguments)
    assert summary["completed_steps"] == 3
    assert summary["optimizer_updates"] == 3
    assert summary["amp_overflow_skips"] == 0
    assert summary["configuration"]["training_ids"] == ["capture-0", "capture-1"]
    assert "log-metric units" in summary["fixed_training_probe"]["scope"]
    assert summary["parameters"] == summary["trainable_parameters"]
    assert file_hash(output / "last.pt") == summary["final_checkpoint_sha256"]
    assert len(list((output / "fixed-training-predictions").glob("*.npz"))) == 2

    with pytest.raises(ValueError, match="completed"):
        train_metric_estimator(**arguments, resume=True)


def test_interrupted_metric_training_restores_exact_cpu_state(tmp_path, monkeypatch):
    manifest = training_manifest(tmp_path)
    reference = tmp_path / "reference"
    interrupted = tmp_path / "interrupted"
    arguments = train_arguments(manifest, reference)
    train_metric_estimator(**arguments)
    original = metric_training._write_json

    def stop_after_first_checkpoint(path, value):
        if path.name == "progress.json" and value["step"] == 1:
            raise RuntimeError("simulated interruption after an atomic checkpoint")

        return original(path, value)

    monkeypatch.setattr(metric_training, "_write_json", stop_after_first_checkpoint)
    arguments["output"] = interrupted

    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_metric_estimator(**arguments)

    assert (interrupted / "last.pt").is_file()
    assert not (interrupted / "summary.json").exists()
    monkeypatch.setattr(metric_training, "_write_json", original)

    with pytest.raises(ValueError, match="differs"):
        changed = {**arguments, "learning_rate": 0.0006}
        train_metric_estimator(**changed, resume=True)

    actual_summary = train_metric_estimator(**arguments, resume=True)
    expected = torch.load(reference / "last.pt", weights_only=True)
    actual = torch.load(interrupted / "last.pt", weights_only=True)
    assert actual_summary["identity_sha256"] == expected["identity_sha256"]
    assert expected["optimizer_updates"] == actual["optimizer_updates"] == 3
    assert expected["pages_rng"] == actual["pages_rng"]
    assert expected["sampler"] == actual["sampler"]

    for name in expected["model"]:
        torch.testing.assert_close(
            actual["model"][name], expected["model"][name], rtol=0, atol=0
        )
