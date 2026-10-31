"""Coding-objective, perimeter, evaluation-budget and source-replay checks."""

import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.ink_coding import (
    InkCodingConfig,
    _determinants,
    coding_cost,
    displaced_mesh,
    optimize_ink_mesh,
    source_ink,
)
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.coding_scanner import InkCodingScanner


def test_coding_cost_prefers_a_controlled_row_pattern_to_a_curved_copy():
    ink = np.zeros((128, 128), dtype=np.float32)

    for row in range(20, 110, 16):
        for column in range(12, 114, 9):
            ink[row : row + 5, column : column + 4] = 1

    y, x = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    curved = cv2.remap(
        ink,
        x.astype(np.float32),
        (y + 6 * np.sin(x / 19)).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    assert coding_cost(ink) < coding_cost(curved)
    assert coding_cost(ink) == coding_cost(ink.copy())


@pytest.mark.parametrize(
    "values", [np.full((20, 20), np.nan), np.full((20, 20), 2), np.zeros((2, 2))]
)
def test_coding_cost_rejects_invalid_fields(values):
    with pytest.raises(ValueError):
        coding_cost(values)


def test_constant_bright_photo_has_no_ink():
    ink = source_ink(np.full((80, 120, 3), 0.8, dtype=np.float32))
    np.testing.assert_allclose(ink, 0, atol=1e-6)


def complete_mesh():
    y, x = np.meshgrid(
        np.linspace(10, 149, 13), np.linspace(10, 109, 11), indexing="ij"
    )
    return np.stack((x, y), axis=-1)


def test_control_displacements_leave_every_perimeter_point_unchanged():
    base = complete_mesh()
    parameters = np.random.default_rng(23).normal(0, 0.01, 18)
    moved = displaced_mesh(base, parameters, (5, 5), (160, 120))
    np.testing.assert_array_equal(moved[[0, -1]], base[[0, -1]])
    np.testing.assert_array_equal(moved[:, [0, -1]], base[:, [0, -1]])
    assert not np.array_equal(moved[1:-1, 1:-1], base[1:-1, 1:-1])


def test_cell_orientation_checks_all_bilinear_corners():
    mesh = np.array([[[0, 0], [1, 0]], [[0, 1], [0.1, 0.1]]])
    determinants = _determinants(mesh)
    assert determinants[0, 0, 0] > 0
    assert determinants.min() < 0


@pytest.mark.parametrize("budget", [1, 2, 24])
def test_blank_photo_keeps_the_complete_chart_and_respects_evaluation_budget(budget):
    photo = np.ones((160, 120, 3), dtype=np.float32)
    base = complete_mesh()
    config = InkCodingConfig(analysis_hw=(64, 48), maximum_evaluations=budget)
    refined, diagnostics = optimize_ink_mesh(photo, base, config)
    np.testing.assert_array_equal(refined, base)
    assert diagnostics["objective_evaluations"] <= budget
    assert diagnostics["perimeter_fixed"] is True
    assert diagnostics["uses_learned_weights"] is False
    assert np.isfinite(diagnostics["final_objective"])


def test_full_scanner_uses_only_photo_and_replays_original_source_pixels():
    photo = np.full((180, 240, 3), 0.15, dtype=np.float32)
    photo[20:160, 20:220] = 0.9
    cv2.rectangle(photo, (65, 55), (175, 120), (0.1, 0.1, 0.1), 2)
    scanner = InkCodingScanner(
        InkCodingConfig(analysis_hw=(64, 48), maximum_evaluations=1),
        maximum_output_edge=256,
    )
    result = scanner.scan(photo)
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["geometry_backend"] == "ink-coding"
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    assert restoration.result.image.ndim == 3
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    np.testing.assert_array_equal(replay.valid, restoration.result.valid)


def test_weight_free_scanner_imports_no_ml_runtime():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'sklearn', 'onnxruntime'}:
        raise RuntimeError('An ML runtime was requested')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.geometry.ink_coding import InkCodingConfig
from oneshotscan.pipeline.coding_scanner import InkCodingScanner
photo = np.full((120, 160, 3), 0.15, dtype=np.float32)
photo[15:105, 20:140] = 0.9
scanner = InkCodingScanner(
    InkCodingConfig(analysis_hw=(64, 48), maximum_evaluations=1),
    maximum_output_edge=128,
)

result = scanner.scan(photo)
assert result['diagnostics']['uses_learned_weights'] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
