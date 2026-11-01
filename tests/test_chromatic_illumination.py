"""Controls for RGB-only directional-color evidence screening."""

import numpy as np
import pytest

from oneshotscan.geometry.chromatic_illumination import (
    ChromaticCueSettings,
    color_rank,
    measure_chromatic_cue,
    select_paper_colors,
    srgb_to_linear,
)


def test_common_spectrum_brightness_has_one_affine_color_dimension():
    brightness = np.linspace(0.15, 0.8, 101)
    colors = brightness[:, None] * np.array([[0.8, 0.9, 1.0]])
    measured = color_rank(colors)
    assert measured["relative_singular_values"][1] < 1e-12
    assert measured["best_affine_rank_one_residual_rms_per_channel"] < 1e-12


def test_three_independent_color_variations_are_detected():
    rng = np.random.default_rng(431)
    colors = rng.uniform(0.2, 0.8, (2000, 3))
    measured = color_rank(colors)
    assert measured["relative_singular_values"][-1] > 0.85
    assert measured["best_affine_rank_one_residual_rms_per_channel"] > 0.1


def test_constant_color_does_not_create_photometric_evidence():
    measured = color_rank(np.full((20, 3), 0.5))
    np.testing.assert_array_equal(measured["centered_singular_rms"], [0, 0, 0])
    np.testing.assert_array_equal(measured["relative_singular_values"], [0, 0, 0])


def test_inverse_transfer_preserves_black_white_and_gray_equalities():
    colors = np.array([[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5]])
    result = srgb_to_linear(colors)
    np.testing.assert_allclose(result[:2], colors[:2])
    np.testing.assert_allclose(result[2], 0.21404114048223255)


@pytest.mark.parametrize("bad", [np.nan, -0.01, 1.01])
def test_inverse_transfer_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        srgb_to_linear(np.array([[bad, 0.5, 0.5]]))


@pytest.mark.parametrize("shape", [(3, 8), (2, 3), (8, 4)])
def test_color_rank_rejects_invalid_input(shape):
    with pytest.raises(ValueError):
        color_rank(np.zeros(shape))


def make_smooth_page():
    photo = np.full((180, 240, 3), 0.12, dtype=np.float32)
    y, x = np.meshgrid(np.linspace(-1, 1, 140), np.linspace(-1, 1, 200), indexing="ij")
    photo[20:160, 20:220] = 0.65 + 0.045 * np.stack((x, y, x * y), axis=-1)
    return photo


def test_rgb_only_selector_retains_source_locations_and_actual_samples():
    photo = make_smooth_page()
    settings = ChromaticCueSettings(spacing=16)
    locations, colors, diagnostics = select_paper_colors(photo, settings)
    assert len(colors) >= 30
    assert locations.shape == (len(colors), 2)
    assert diagnostics["learned_weights"] is False
    assert diagnostics["selection_input"] == "ordinary RGB only"

    for location, color in zip(locations, colors):
        x, y = location.astype(int)
        patch = photo[y - 4 : y + 5, x - 4 : x + 5]
        np.testing.assert_allclose(color, np.median(patch, axis=(0, 1)))


def test_color_screen_explicitly_does_not_qualify_scanner_accuracy():
    result = measure_chromatic_cue(make_smooth_page())
    assert result["status"] == "measured"
    assert result["qualifies_scanner_accuracy"] is False
    assert result["encoded_rank"]["relative_singular_values"][-1] > 0.2


@pytest.mark.parametrize(
    "settings",
    [
        ChromaticCueSettings(patch_radius=0),
        ChromaticCueSettings(spacing=8),
        ChromaticCueSettings(maximum_patches=7),
        ChromaticCueSettings(maximum_relative_texture=0),
        ChromaticCueSettings(border_fraction=0.1),
    ],
)
def test_invalid_selection_settings_fail_before_inference(settings):
    with pytest.raises(ValueError):
        select_paper_colors(make_smooth_page(), settings)
