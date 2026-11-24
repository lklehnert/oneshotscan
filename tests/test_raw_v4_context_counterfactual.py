import numpy as np
import pytest

from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.intrinsic import render_field
from scripts.evaluate_raw_v4_context_counterfactual import (
    MATERIAL_PROFILES,
    change_metrics,
    crossed_metrics,
    isolate_intervention,
    material_edit,
)


def test_exterior_control_keeps_the_page_and_collar_byte_identical():
    original = np.full((50, 50, 3), 0.8, dtype=np.float32)
    relit = original * 0.6
    paper = np.zeros(original.shape[:2], dtype=bool)
    paper[12:38, 12:38] = True

    on_page, exterior = isolate_intervention(original, relit, paper, guard_px=3)

    np.testing.assert_array_equal(on_page[9:41, 9:41], relit[9:41, 9:41])
    np.testing.assert_array_equal(exterior[9:41, 9:41], original[9:41, 9:41])
    np.testing.assert_array_equal(on_page[:9], original[:9])
    np.testing.assert_array_equal(exterior[:9], relit[:9])


def test_identity_exterior_response_is_scored_without_changed_pixels():
    raw = np.full((20, 20, 3), 0.6, dtype=np.float32)
    support = np.ones(raw.shape[:2], dtype=bool)
    zeros = np.zeros_like(raw)
    baseline = render_field(raw, support, zeros)

    assert change_metrics(baseline, baseline, zeros, support) == {
        "rgb_mae": 0.0,
        "delta_log_mae": 0.0,
        "changed_rgb_mae": None,
        "unchanged_rgb_mae": 0.0,
    }


@pytest.mark.parametrize("profile", MATERIAL_PROFILES)
def test_material_edit_is_interior_and_reports_exact_transmission(profile):
    photo = np.full((112, 124, 3), 0.73, dtype=np.float32)
    paper = np.zeros(photo.shape[:2], dtype=bool)
    paper[11:101, 12:114] = True

    edited, depth = material_edit(photo, paper, profile, 3)
    affected = depth.max(axis=-1) > 0
    assert (affected & paper).any()
    assert not affected[~paper].any()
    np.testing.assert_array_equal(edited[:15], photo[:15])
    np.testing.assert_array_equal(edited[~affected], photo[~affected])
    np.testing.assert_allclose(
        srgb_to_linear(edited[affected]),
        srgb_to_linear(photo[affected]) * np.exp(-depth[affected]),
        atol=2e-7,
    )


def test_crossed_evaluation_separates_ignored_light_from_print_removal():
    base = np.zeros((6, 8, 3), dtype=np.float32)
    support = np.ones(base.shape[:2], dtype=bool)
    light = base.copy()
    light[:, 2:6] = 0.5
    print_depth = base.copy()
    print_depth[1:5, 3:7] = 0.25

    correct = crossed_metrics(base, base, light, light, support, light, print_depth)
    assert all(value == 0 for value in correct.values())

    removes_print = crossed_metrics(
        base, print_depth, light, light + print_depth, support, light, print_depth
    )
    assert removes_print["light_on_print_log_mae"] == 0
    assert removes_print["material_in_shadow_log_mae"] == 0.25

    ignores_light = crossed_metrics(base, base, base, base, support, light, print_depth)
    assert ignores_light["overlap_log_mae"] == 0.5
    assert ignores_light["material_in_shadow_log_mae"] == 0
