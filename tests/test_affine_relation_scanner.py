"""Complete RGB-only integration and explicit no-relation controls."""

import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.repeated_motifs import MotifMatch, PrintedMotif
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline import affine_relation_scanner as scanner_module
from oneshotscan.pipeline.affine_relation_scanner import (
    AffineRelationScanner,
    boundary_observations,
    supported_affine_relations,
)


def flat_photo():
    photo = np.full((220, 300, 3), 0.13, dtype=np.float32)
    photo[25:195, 30:270] = 0.92
    cv2.putText(
        photo,
        "MEME MEME",
        (70, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0.12, 0.12, 0.12),
        1,
        cv2.LINE_AA,
    )
    return photo


def test_boundary_constraints_do_not_assign_uniform_material_arclength():
    mesh = np.zeros((7, 5, 2), dtype=float)
    mesh[..., 0] = np.linspace(5, 40, 5)[None]
    mesh[..., 1] = np.linspace(8, 70, 7)[:, None]
    points, axes, values = boundary_observations(mesh)
    assert points.shape == (24, 2)
    np.testing.assert_array_equal(axes[:5], 1)
    np.testing.assert_array_equal(values[:5], 0)
    np.testing.assert_array_equal(axes[5:12], 0)
    np.testing.assert_array_equal(values[5:12], 1)


def test_boundary_only_scanner_preserves_source_pixel_replay_and_complete_domain():
    photo = flat_photo()
    scanner = AffineRelationScanner(use_relations=False, maximum_output_edge=256)
    result = scanner.scan(photo)
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    assert result["grid"]["xy"].shape == (89, 61, 2)
    assert restoration.backward.valid.mean() > 0.99
    assert not result["diagnostics"]["uses_learned_weights"]
    assert result["diagnostics"]["chart"]["relative_affine_observations"] == 0
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    assert len(result["diagnostics"]["source_cue_xy"]) == 228
    assert result["geometry_parameters"]["affine_relation_matrices"].shape == (0, 2, 2)


def test_no_supported_motifs_is_an_explicit_identical_geometry_control(monkeypatch):
    monkeypatch.setattr(
        scanner_module,
        "detect_printed_motifs",
        lambda *args, **kwargs: [],
    )
    photo = flat_photo()
    with_relations = AffineRelationScanner(maximum_output_edge=256).scan(photo)
    control = AffineRelationScanner(use_relations=False, maximum_output_edge=256).scan(
        photo
    )
    np.testing.assert_array_equal(with_relations["grid"]["xy"], control["grid"]["xy"])
    assert with_relations["diagnostics"]["chart"]["relative_affine_observations"] == 0
    assert with_relations["diagnostics"]["motifs_inside_detected_page"] == 0


def test_actual_motif_frontend_and_integrable_solver_run_together():
    photo = flat_photo()
    result = AffineRelationScanner(maximum_output_edge=256).scan(photo)
    diagnostics = result["diagnostics"]
    registration = diagnostics["motif_registration"]

    assert registration["detection"]["detected_motifs"] > 0
    assert diagnostics["motifs_inside_detected_page"] > 0
    assert diagnostics["chart"]["relative_affine_observations"] >= 0
    assert diagnostics["inverse"]["inverse_material_residual_max"] < 1e-6

    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)


def motif(point, transform=None):
    return PrintedMotif(
        np.asarray(point, dtype=float),
        np.eye(3) if transform is None else np.asarray(transform, dtype=float),
        np.zeros((48, 48), dtype=np.float32),
        np.zeros(5),
        0,
    )


def test_only_cycle_supported_affines_enter_the_global_solver():
    motifs = [motif([30, 40]), motif([90, 80]), motif([160, 50])]
    matches = [
        MotifMatch(0, 1, np.eye(3), np.eye(3), 0.99, 0.01, 2, 0.02),
        MotifMatch(1, 2, np.eye(3), np.eye(3), 0.999, 0.01, 0, None),
        MotifMatch(0, 2, np.diag([100, 0.01, 1]), np.eye(3), 0.999, 0.01, 3, 0.01),
    ]
    relations = supported_affine_relations(motifs, matches, maximum_relations=10)
    assert len(relations) == 1
    np.testing.assert_array_equal(relations[0].first_xy, [30, 40])
    np.testing.assert_array_equal(relations[0].second_xy, [90, 80])
    np.testing.assert_array_equal(relations[0].second_from_first, np.eye(2))
    assert 0 < relations[0].confidence <= 1


def test_complete_scanner_imports_and_runs_without_an_ml_runtime():
    code = """
import builtins
import numpy as np

original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'onnxruntime', 'transformers'}:
        raise RuntimeError('An ML runtime was requested')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
from oneshotscan.pipeline.affine_relation_scanner import AffineRelationScanner

photo = np.full((160, 220, 3), 0.12, dtype=np.float32)
photo[20:140, 25:195] = 0.9
result = AffineRelationScanner(maximum_output_edge=256).scan(photo)
assert result['diagnostics']['uses_learned_weights'] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, text=True, capture_output=True
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "settings",
    [
        {"use_relations": 1},
        {"grid_hw": (1, 7)},
        {"maximum_motifs": True},
        {"maximum_relations": 0},
        {"maximum_output_edge": 64},
    ],
)
def test_invalid_scanner_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="settings"):
        AffineRelationScanner(**settings)


def test_constant_rgb_is_rejected_without_inventing_a_page():
    with pytest.raises(ValueError):
        AffineRelationScanner(use_relations=False).scan(np.full((80, 100, 3), 0.5))
