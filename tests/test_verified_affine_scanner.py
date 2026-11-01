"""RGB-only learned evidence selection shares the measured classical decoder."""

import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.geometry.affine_verifier import (
    AffineObservationVerifier,
    save_affine_verifier,
)
from oneshotscan.geometry.repeated_motifs import MotifMatch, PrintedMotif
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.affine_relation_scanner import (
    AffineRelationScanner,
    supported_affine_relations,
)
from oneshotscan.pipeline.verified_affine_scanner import VerifiedAffineScanner


def checkpoint(tmp_path, *, threshold=0.99):
    model = AffineObservationVerifier()

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    path = tmp_path / "verifier.pt"
    save_affine_verifier(
        path,
        model,
        {"threshold": threshold, "identity_sha256": "synthetic-test-only"},
    )
    return path


def photo():
    image = np.full((220, 300, 3), 0.13, dtype=np.float32)
    image[25:195, 30:270] = 0.92
    cv2.putText(
        image,
        "MEME MEME",
        (70, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0.12, 0.12, 0.12),
        1,
        cv2.LINE_AA,
    )
    return image


def motifs_and_matches():
    motifs = []

    for point in ([50.0, 70.0], [150.0, 80.0], [200.0, 90.0]):
        transform = np.eye(3)
        transform[:2, 2] = np.asarray(point) - 23.5
        motifs.append(
            PrintedMotif(
                np.asarray(point),
                transform,
                np.zeros((48, 48), dtype=np.float32),
                np.zeros(5),
                0,
            )
        )

    matches = [
        MotifMatch(0, 1, np.eye(3), np.eye(3), 0.99, 0.01, 0, None),
        MotifMatch(1, 2, np.eye(3), np.eye(3), 0.99, 0.01, 2, 0.02),
    ]
    return motifs, matches


def test_default_selection_hook_preserves_the_original_untrained_rule():
    motifs, matches = motifs_and_matches()
    selected, diagnostics = AffineRelationScanner().select_relations(
        photo(), motifs, matches
    )
    expected = supported_affine_relations(motifs, matches, maximum_relations=400)
    assert len(selected) == len(expected) == 1
    np.testing.assert_array_equal(selected[0].first_xy, expected[0].first_xy)
    np.testing.assert_array_equal(
        selected[0].second_from_first, expected[0].second_from_first
    )
    assert selected[0].confidence == expected[0].confidence
    assert "untrained" in diagnostics["rule"]


def test_learned_selection_can_accept_an_acyclic_observation_without_geometry_labels(
    tmp_path, monkeypatch
):
    scanner = VerifiedAffineScanner(checkpoint(tmp_path, threshold=0.8))
    motifs, matches = motifs_and_matches()
    monkeypatch.setattr(
        scanner.verifier,
        "probabilities",
        lambda *args: np.array([0.95, 0.2], dtype=np.float32),
    )
    selected, diagnostics = scanner.select_relations(photo(), motifs, matches)
    assert len(selected) == 1
    np.testing.assert_array_equal(selected[0].first_xy, motifs[0].source_xy)
    assert diagnostics["selected_candidate_indices"] == [0]
    assert diagnostics["requires_triangle_cycle"] is False


def test_no_selected_relations_matches_the_boundary_control_and_source_pixels(tmp_path):
    scanner = VerifiedAffineScanner(checkpoint(tmp_path), maximum_output_edge=256)
    image = photo()
    result = scanner.scan(image)
    control = AffineRelationScanner(use_relations=False, maximum_output_edge=256).scan(
        image
    )
    np.testing.assert_array_equal(result["grid"]["xy"], control["grid"]["xy"])
    assert result["diagnostics"]["uses_learned_weights"] is True
    assert result["diagnostics"]["chart"]["relative_affine_observations"] == 0
    assert scanner.receipt["coarse_learned_mapper_used"] is False
    assert len(scanner.model_hashes["affine_observation_verifier"]) == 64
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(image, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)


@pytest.mark.parametrize("threshold", [None, True, 0, 1, float("nan")])
def test_missing_or_invalid_calibration_is_rejected(tmp_path, threshold):
    with pytest.raises(ValueError, match="calibrated threshold"):
        VerifiedAffineScanner(checkpoint(tmp_path, threshold=threshold))


def test_inference_does_not_import_geometry_label_or_training_helpers(tmp_path):
    path = checkpoint(tmp_path)
    code = """
import builtins
import sys
import torch

original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.startswith('oneshotscan.evaluation') or name in {
        'oneshotscan.data.affine_verifier_data',
    }:
        raise RuntimeError('A training or scoring helper was requested')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
from oneshotscan.pipeline.verified_affine_scanner import VerifiedAffineScanner
scanner = VerifiedAffineScanner(sys.argv[1])
assert scanner.receipt['coarse_learned_mapper_used'] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        env=environment,
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr
