"""Optical moment controls for a new calibration-free RGB cue extractor."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from scipy.special import erf

from oneshotscan.geometry.chromatic_defocus import (
    EdgeBlurConfig,
    edge_spread_moments,
    spectral_edge_blur,
)


def gaussian_profiles(sigmas, *, offsets=None, center=0.0):
    offsets = np.linspace(-6, 6, 301) if offsets is None else offsets
    sigmas = np.asarray(sigmas)
    profiles = 0.5 + 0.4 * erf((offsets[:, None] - center) / (np.sqrt(2) * sigmas))
    return profiles[None], offsets


def test_synthetic_channel_spreads_recover_known_native_pixel_variances():
    sigmas = np.array([0.4, 0.8, 1.2])
    profiles, offsets = gaussian_profiles(sigmas)
    measured = edge_spread_moments(profiles, offsets)
    np.testing.assert_allclose(
        measured["variance_source_px_squared"][0], sigmas**2, atol=0.002
    )
    np.testing.assert_allclose(measured["centroid_source_px"], 0, atol=1e-8)
    assert measured["channel_valid"].all()


def test_edge_polarity_and_channel_gain_do_not_create_spectral_blur():
    profiles, offsets = gaussian_profiles([0.7, 0.7, 0.7])
    transformed = 0.15 + profiles * np.array([0.65, 0.5, 0.4])
    transformed[..., 1] = 1 - transformed[..., 1]
    measured = edge_spread_moments(transformed, offsets)
    np.testing.assert_allclose(measured["variance_source_px_squared"], 0.49, atol=0.002)
    assert measured["channel_valid"].all()


def test_shifting_edge_preserves_variance_and_measures_centroid():
    profiles, offsets = gaussian_profiles([0.5, 0.7, 1.0], center=0.6)
    measured = edge_spread_moments(profiles, offsets)
    np.testing.assert_allclose(measured["centroid_source_px"], 0.6, atol=2e-6)
    np.testing.assert_allclose(
        measured["variance_source_px_squared"], [[0.25, 0.49, 1.0]], atol=0.002
    )


def test_reversing_profile_does_not_change_variance():
    profiles, offsets = gaussian_profiles([0.4, 0.9, 1.1], center=0.4)
    original = edge_spread_moments(profiles, offsets)
    reversed_profile = edge_spread_moments(profiles[:, ::-1], offsets)
    np.testing.assert_allclose(
        original["variance_source_px_squared"],
        reversed_profile["variance_source_px_squared"],
        atol=1e-10,
    )
    np.testing.assert_allclose(
        original["centroid_source_px"],
        -reversed_profile["centroid_source_px"],
        atol=1e-10,
    )


def test_nonmonotone_ink_stroke_is_rejected_as_a_step():
    offsets = np.linspace(-4, 4, 65)
    bump = 0.2 + 0.6 * np.exp(-(offsets**2))
    profiles = np.tile(bump[None, :, None], (1, 1, 3))
    measured = edge_spread_moments(profiles, offsets)
    assert not measured["channel_valid"].any()


def test_flat_profile_and_insufficient_channel_contrast_remain_unsupported():
    profiles, offsets = gaussian_profiles([0.7, 0.7, 0.7])
    profiles[..., 1] = 0.5
    measured = edge_spread_moments(profiles, offsets)
    assert measured["channel_valid"][0].tolist() == [True, False, True]
    empty = edge_spread_moments(np.empty((0, len(offsets), 3)), offsets)
    assert empty["channel_valid"].shape == (0, 3)


@pytest.mark.parametrize(
    "values",
    [
        {"profile_samples": 8},
        {"maximum_candidates": 0},
        {"profile_radius": float("nan")},
        {"minimum_contrast": 0},
    ],
)
def test_configuration_rejects_invalid_counts_and_thresholds(values):
    with pytest.raises(ValueError):
        EdgeBlurConfig(**values)


def test_profiles_require_finite_rgb_and_uniform_increasing_offsets():
    profiles, offsets = gaussian_profiles([0.7, 0.7, 0.7])

    with pytest.raises(ValueError, match="uniformly"):
        edge_spread_moments(profiles, offsets**3)

    with pytest.raises(ValueError, match="Finite"):
        edge_spread_moments(profiles * np.nan, offsets)


def synthetic_photo():
    photo = np.full((240, 320, 3), 0.1, dtype=np.float32)
    photo[25:215, 35:285] = 0.9
    photo[80:160, 100:220] = 0.15
    sigmas = [0.6, 0.9, 1.2]

    for channel, sigma in enumerate(sigmas):
        photo[..., channel] = cv2.GaussianBlur(photo[..., channel], (0, 0), sigma)

    return photo


def test_rgb_only_frontend_extracts_bounded_source_pixel_measurements():
    photo = synthetic_photo()
    original = photo.copy()
    configuration = replace(EdgeBlurConfig(), maximum_candidates=80)
    measured = spectral_edge_blur(photo, configuration=configuration)
    diagnostics = measured["diagnostics"]
    assert 4 <= diagnostics["accepted_edges"] <= diagnostics["candidate_edges"] <= 80
    assert diagnostics["uses_learned_weights"] is False
    assert diagnostics["depth_inferred"] is False
    np.testing.assert_array_equal(photo, original)
    points = measured["points_source_px"]
    assert ((points >= 0) & (points < [320, 240])).all()
    assert measured["spectral_variance_difference_source_px_squared"].shape == (
        len(points),
        2,
    )
    assert np.isfinite(measured["variance_source_px_squared"]).all()
    differences = measured["spectral_variance_difference_source_px_squared"]
    assert np.median(differences[:, 0]) < -0.2
    assert np.median(differences[:, 1]) > 0.3


def test_extractor_imports_no_ml_runtime():
    code = """
import builtins
original_import = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'onnxruntime', 'transformers'}:
        raise RuntimeError('An ML runtime was requested')

    return original_import(name, *args, **kwargs)

builtins.__import__ = checked
from oneshotscan.geometry.chromatic_defocus import EdgeBlurConfig
assert EdgeBlurConfig().maximum_candidates == 4096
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
