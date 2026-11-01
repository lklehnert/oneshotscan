"""Posthoc color-reference controls keep frozen selection and support explicit."""

from copy import deepcopy

import numpy as np
import pytest

from oneshotscan.evaluation.chromatic_reference_audit import (
    compare_reference,
    patch_medians,
    summarize,
)


def fixture_images():
    locations = np.array([(x, y) for y in (3, 8, 13) for x in (3, 8, 13)])
    rng = np.random.default_rng(42)
    colors = rng.uniform(0.3, 0.8, (9, 3))
    brightness = np.linspace(0.25, 0.75, 9)
    photo = np.full((17, 17, 3), 0.5)
    illumination = photo.copy()
    target = photo.copy()

    for index, (x, y) in enumerate(locations):
        photo[y - 1 : y + 2, x - 1 : x + 2] = colors[index]
        illumination[y - 1 : y + 2, x - 1 : x + 2] = brightness[index]
        target[y - 1 : y + 2, x - 1 : x + 2] = colors[index]

    reference = {
        "illumination_rgb": illumination,
        "target_rgb": target,
        "support": np.ones(photo.shape[:2], dtype=bool),
    }
    return photo, reference, locations, colors


def test_printed_color_can_have_rank_three_with_rank_one_reference_illumination():
    photo, reference, locations, colors = fixture_images()
    measured = compare_reference(photo, reference, locations, colors, radius=1)
    assert measured["status"] == "measured"
    assert measured["selected_patches"] == measured["fully_supported_patches"] == 9
    assert measured["observation_replay_max_abs"] == 0
    assert measured["rank"]["observed_rgb"]["relative_singular_values"][-1] > 0.2
    assert (
        measured["rank"]["composition_illumination_rgb"]["relative_singular_values"][1]
        < 1e-12
    )
    assert (
        measured["rank"]["composition_target_rgb"]["relative_singular_values"][-1] > 0.2
    )


def test_all_pixels_of_a_patch_must_have_reference_support():
    photo, reference, locations, colors = fixture_images()
    reference["support"][2, 2] = False
    measured = compare_reference(photo, reference, locations, colors, radius=1)
    assert measured["selected_patches"] == 9
    assert measured["fully_supported_patches"] == 8
    assert measured["unsupported_patches"] == 1
    assert measured["rank"]["observed_rgb"]["patches"] == 8


def test_insufficient_supported_case_stays_counted():
    photo, reference, locations, colors = fixture_images()
    reference["support"][:] = False
    measured = compare_reference(photo, reference, locations, colors, radius=1)
    summary = summarize([measured])
    assert measured["status"] == "insufficient_supported_patches"
    assert measured["rank"] == {}
    assert summary["captures"] == summary["insufficient_supported_captures"] == 1
    assert summary["unsupported_patches"] == 9
    assert summary["measured_captures"] == 0


def test_changed_recorded_observations_fail_before_comparing_references():
    photo, reference, locations, colors = fixture_images()
    colors[0, 0] += 0.001

    with pytest.raises(ValueError, match="do not replay"):
        compare_reference(photo, reference, locations, colors, radius=1)


def test_out_of_range_reference_is_never_clipped_for_linear_rank():
    photo, reference, locations, colors = fixture_images()
    reference["illumination_rgb"][:] = 1.02
    measured = compare_reference(photo, reference, locations, colors, radius=1)
    assert (
        measured["outside_srgb_unit_range_patches"]["composition_illumination_rgb"] == 9
    )
    assert "composition_illumination_rgb" not in measured["linear_rank"]
    assert (
        measured["rank"]["composition_illumination_rgb"]["centered_singular_rms"][0]
        < 1e-12
    )


def test_reference_audit_preserves_its_arrays_and_selection():
    photo, reference, locations, colors = fixture_images()
    originals = deepcopy((photo, reference, locations, colors))
    compare_reference(photo, reference, locations, colors, radius=1)
    np.testing.assert_array_equal(photo, originals[0])
    np.testing.assert_array_equal(locations, originals[2])
    np.testing.assert_array_equal(colors, originals[3])

    for key in reference:
        np.testing.assert_array_equal(reference[key], originals[1][key])


@pytest.mark.parametrize(
    "locations",
    [
        np.array([[0, 0]]),
        np.array([[16, 16]]),
        np.array([[3.1, 3]]),
        np.array([[np.nan, 3]]),
    ],
)
def test_invalid_frozen_locations_are_rejected(locations):
    with pytest.raises(ValueError):
        patch_medians(np.ones((17, 17, 3)), locations, 1)


def test_patch_medians_match_exact_channel_medians():
    photo, _, locations, colors = fixture_images()
    np.testing.assert_array_equal(patch_medians(photo, locations, 1), colors)
