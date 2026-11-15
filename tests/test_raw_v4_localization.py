"""Source-only localization gate, independent of trained models and examples."""

import cv2
import numpy as np
import pytest

from research.raw_v4_boundary.geometry import unit_grid
from research.raw_v4_localization.predictor import _CachedForeground, select_localized


def fixture():
    uv = unit_grid((45, 31))
    angle = np.deg2rad(30)
    matrix = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    candidate = (uv - 0.5) * [180, 290] @ matrix + [250, 250]
    mask = np.zeros((500, 500), np.uint8)
    corners = candidate[[0, 0, -1, -1], [0, -1, -1, 0]]
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    anchor = uv * 499
    return mask, anchor, candidate


def test_substantial_isolation_failure_can_select_valid_pose():
    mask, anchor, candidate = fixture()
    result = select_localized(
        mask, anchor, candidate, {"used": True, "axis_departure_degrees": 30}
    )

    assert result["geometry_diagnostics"]["localization_rescue_used"]
    np.testing.assert_array_equal(result["xy"], candidate)
    assert not np.shares_memory(result["xy"], candidate)


def test_already_localized_page_keeps_exact_anchor():
    mask, _, candidate = fixture()
    result = select_localized(
        mask, candidate, candidate + 10, {"used": True, "axis_departure_degrees": 30}
    )

    assert not result["geometry_diagnostics"]["localization_rescue_used"]
    np.testing.assert_array_equal(result["xy"], candidate)


@pytest.mark.parametrize(
    "pose", [{"used": False}, {"used": True, "axis_departure_degrees": 9.9}]
)
def test_unavailable_or_axis_aligned_pose_does_not_override_anchor(pose):
    mask, anchor, candidate = fixture()
    result = select_localized(mask, anchor, candidate, pose)

    np.testing.assert_array_equal(result["xy"], anchor)
    assert not result["geometry_diagnostics"]["localization_rescue_used"]


def test_small_interior_crop_is_not_accepted_as_page_isolation():
    mask, anchor, candidate = fixture()
    crop = candidate * 0.6 + candidate.mean(axis=(0, 1)) * 0.4
    result = select_localized(
        mask, anchor, crop, {"used": True, "axis_departure_degrees": 30}
    )

    np.testing.assert_array_equal(result["xy"], anchor)
    assert (
        "both isolate and cover"
        in result["geometry_diagnostics"]["localization_fallback"]
    )


def test_invalid_candidate_is_not_repaired_by_relaxing_guard():
    mask, anchor, candidate = fixture()
    result = select_localized(
        mask, anchor, candidate[:, ::-1], {"used": True, "axis_departure_degrees": 30}
    )

    np.testing.assert_array_equal(result["xy"], anchor)
    assert "invalid pose" in result["geometry_diagnostics"]["localization_fallback"]


def test_empty_mask_is_not_a_success():
    mask, anchor, candidate = fixture()
    result = select_localized(
        np.zeros_like(mask),
        anchor,
        candidate,
        {"used": True, "axis_departure_degrees": 30},
    )

    np.testing.assert_array_equal(result["xy"], anchor)
    assert "undefined" in result["geometry_diagnostics"]["localization_fallback"]


def test_cached_mask_is_independent_and_checks_original_dimensions():
    mask, _, _ = fixture()
    cached = _CachedForeground(mask)
    returned = cached.predict(np.zeros((500, 500, 3)))
    returned[:] = 0

    assert np.any(cached.mask)
    with pytest.raises(ValueError, match="dimensions"):
        cached.predict(np.zeros((100, 100, 3)))
