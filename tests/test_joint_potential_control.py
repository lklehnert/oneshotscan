"""Small synthetic lifecycle controls for the new hard joint-potential trial."""

import json

import numpy as np
import pytest
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.joint_potential_control import load_fixed_data, train


def make_cache(path):
    path.mkdir()
    rng = np.random.default_rng(211)
    images = rng.uniform(0.1, 0.9, (8, 3, 32, 32)).astype(np.float32)
    square = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]])
    targets = np.repeat(square[None], 8, axis=0).astype(np.float32) * 639
    arrays = path / "fixed-compositions.npz"
    np.savez_compressed(
        arrays, images=images, targets=targets, log_aspect=np.zeros(8, np.float32)
    )
    report = {
        "scope": "synthetic lifecycle test; no dataset accuracy",
        "selected_ids": [f"synthetic-{index}" for index in range(8)],
        "arrays_sha256": file_hash(arrays),
        "configuration": {"image_edge": 32, "grid_hw": [2, 2], "analysis_edge": 640},
    }
    (path / "report.json").write_text(json.dumps(report))


def test_existing_trial_is_refused_before_loading_any_dataset(tmp_path):
    output = tmp_path / "existing-trial"
    output.mkdir()

    with pytest.raises(FileExistsError, match="Inspect existing"):
        train(tmp_path / "missing-data", output, device="cpu")


def test_frozen_arrays_are_verified_and_scaled_to_source_units(tmp_path):
    cache = tmp_path / "cache"
    make_cache(cache)
    _, images, targets, aspects = load_fixed_data(cache, "cpu")
    assert images.shape == (8, 3, 32, 32)
    assert targets.shape == (8, 4, 2)
    assert aspects.shape == (8,)
    torch.testing.assert_close(targets[0, 0], torch.tensor([0.2, 0.2]))

    with (cache / "fixed-compositions.npz").open("ab") as stream:
        stream.write(b"tampered")

    with pytest.raises(ValueError, match="differ from their receipt"):
        load_fixed_data(cache, "cpu")


def test_synthetic_train_checkpoint_and_joint_control_remain_diagnostic(tmp_path):
    cache = tmp_path / "cache"
    output = tmp_path / "trial"
    make_cache(cache)
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        summary = train(cache, output, steps=2, device="cpu", joint_iterations=2)
    finally:
        torch.use_deterministic_algorithms(previous)

    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["step"] == summary["completed_steps"] == 2
    assert summary["complete"] is True
    assert summary["qualifies_scanner_accuracy"] is False
    assert summary["identity"]["pretrained_weights"] is False
    assert summary["identity"]["initial_parameter_sha256"]
    metrics = summary["free_running_training_control"]
    assert metrics["qualifies_scanner_accuracy"] is False
    assert len(metrics["joint_solver"]) == 8
    assert "retained candidates only" in metrics["bound_scope"]
    assert summary["checkpoint_sha256"] == file_hash(output / "last.pt")
