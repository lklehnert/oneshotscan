"""Executable guards for the new, fixed-chart learned-control comparison."""

import json

import numpy as np
from PIL import Image
import pytest

from research.raw_v3_learning.predictor import (
    MANIFEST_SHA256,
    SELECTION_SHA256,
    selected_checkpoint,
    sha256,
)
from oneshotscan.geometry.rgb_grid import UPSTREAM_CHECKPOINT_SHA256
from oneshotscan.pipeline.raw_scan import render_raw
from scripts.compare_raw_v3_learning import dense_errors, store_map


def rectangle():
    y, x = np.meshgrid(np.linspace(1, 18, 5), np.linspace(1, 14, 4), indexing="ij")
    return np.stack([x, y], -1)


def test_fixed_chart_never_selects_target_rotation():
    grid = rectangle()
    assert np.max(dense_errors(grid, "endpoints", grid, (20, 16))) < 1e-12
    error = dense_errors(np.rot90(grid), "endpoints", grid, (20, 16))
    assert np.median(error) > 5


def test_rejection_and_outside_penalties():
    grid = rectangle()
    penalty = np.hypot(20, 16)
    assert np.all(dense_errors(None, None, grid, (20, 16), "rejected") == penalty)
    shifted = grid + [30, 0]
    assert np.all(dense_errors(shifted, "endpoints", grid, (20, 16)) == penalty)


def test_rendered_preview_is_direct_original_replay(tmp_path):
    source = np.random.default_rng(2).random((20, 16, 3), dtype=np.float32)
    directory = tmp_path / "preview"
    assert store_map(directory, source, rectangle(), "endpoints", True) is None
    with np.load(directory / "backward-map.npz", allow_pickle=False) as saved:
        replay, valid = render_raw(source, saved["xy"], tuple(saved["output_hw"]))
    with Image.open(directory / "scan.png") as image:
        actual = np.asarray(image)
    np.testing.assert_array_equal(
        actual, np.rint(np.clip(replay, 0, 1) * 255).astype(np.uint8)
    )
    with Image.open(directory / "valid.png") as image:
        np.testing.assert_array_equal(np.asarray(image) > 0, valid)


def test_invalid_map_is_kept_without_rgb_render(tmp_path):
    grid = rectangle()[:, ::-1]
    directory = tmp_path / "invalid"
    assert store_map(directory, np.zeros((20, 16, 3)), grid, "endpoints", True)
    assert (directory / "backward-map.npz").is_file()
    assert not (directory / "scan.png").exists()


def experiment_fixture(tmp_path):
    from pathlib import Path

    config = {
        "mode": "full",
        "steps": 2000,
        "eval_every": 500,
        "batch_size": 4,
        "seed": 20261115,
        "manifest_sha256": MANIFEST_SHA256,
        "selection_sha256": SELECTION_SHA256,
        "initial_checkpoint_sha256": UPSTREAM_CHECKPOINT_SHA256,
        "scoring": "fixed native chart; no label-dependent orientation selection",
        "source_sha256": sha256(Path("research/raw_v3_learning/fine_tune.py")),
        "data_source_sha256": sha256(Path("research/raw_v3_learning/data.py")),
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    for step in range(0, 2001, 500):
        directory = tmp_path / f"development-{step:05d}"
        directory.mkdir()
        (directory / "report.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "per_sample": [{}] * 64,
                    "selection_mean_capture_median_px": 1 + step / 2000,
                }
            )
        )
    (tmp_path / "best-step.json").write_text(json.dumps({"step": 0, "score": 1.0}))


def test_global_selection_can_retain_untrained_control(tmp_path):
    experiment_fixture(tmp_path)
    checkpoint, _, winner = selected_checkpoint(tmp_path)
    assert checkpoint.name == "step-00000.pt"
    assert winner == {"step": 0, "score": 1.0}


def test_per_capture_or_changed_selection_is_refused(tmp_path):
    experiment_fixture(tmp_path)
    (tmp_path / "best-step.json").write_text(json.dumps({"step": 2000, "score": 2.0}))
    with pytest.raises(ValueError, match="global development rule"):
        selected_checkpoint(tmp_path)


def test_missing_fixed_interval_is_refused(tmp_path):
    experiment_fixture(tmp_path)
    (tmp_path / "development-00500" / "report.json").unlink()
    with pytest.raises(FileNotFoundError):
        selected_checkpoint(tmp_path)
