"""Synthetic boundary tests; no photos, weights or digital references."""

import cv2
import numpy as np
import pytest

from oneshotscan.pipeline.raw_scan import check_grid
from research.raw_v4_boundary.geometry import (
    GRID_HW,
    boundary_variants,
    coons_patch,
    contour_borders,
    fit_border,
    mask_agreement,
    perimeter,
    unit_grid,
)


def rectangle():
    mask = np.zeros((320, 320), np.uint8)
    mask[50:271, 70:241] = 255
    grid = unit_grid(GRID_HW) * [170, 220] + [70, 50]
    return mask, grid


def test_coons_reproduces_affine_field_and_exact_boundaries():
    uv = unit_grid((19, 23))
    expected = uv @ np.array([[130, 20], [-15, 180]]) + [40, 50]
    actual = coons_patch(expected[0], expected[-1], expected[:, 0], expected[:, -1])

    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[:, -1], expected[:, -1])
    check_grid(actual)


def test_curve_fitting_keeps_endpoints_and_a_straight_line():
    parameter = np.linspace(0, 1, 300)
    points = np.array([13, 9]) + parameter[:, None] * [81, 120]
    result = fit_border(points, 61)

    np.testing.assert_allclose(
        result,
        np.array([13, 9]) + np.linspace(0, 1, 61)[:, None] * [81, 120],
        atol=1e-11,
    )
    np.testing.assert_array_equal(result[[0, -1]], points[[0, -1]])


def test_perimeter_visits_boundary_nodes_once():
    grid = unit_grid((3, 4))
    boundary = perimeter(grid)

    assert boundary.shape == (10, 2)
    assert len(np.unique(boundary, axis=0)) == 10
    np.testing.assert_array_equal(boundary[0], [0, 0])


def test_mask_agreement_distinguishes_background_from_photo_support():
    mask, accurate = rectangle()
    entire_photo = unit_grid(GRID_HW) * 319
    accurate_scores = mask_agreement(accurate, mask)
    wrong_scores = mask_agreement(entire_photo, mask)

    assert accurate_scores["sampled_paper_fraction"] == 1
    assert accurate_scores["predicted_paper_coverage"] == 1
    assert accurate_scores["mask_footprint_iou"] == 1
    assert wrong_scores["sampled_paper_fraction"] < 0.5
    assert wrong_scores["predicted_paper_coverage"] == 1
    assert not accurate_scores["independent_ground_truth"]


@pytest.mark.parametrize("turn", range(4))
def test_contour_registration_uses_predicted_cyclic_chart(turn):
    mask, anchor = rectangle()
    anchor = np.rot90(anchor, turn)
    borders = contour_borders(mask, anchor)
    result = coons_patch(*borders)
    expected_corners = np.array(
        [anchor[0, 0], anchor[0, -1], anchor[-1, -1], anchor[-1, 0]]
    )
    result_corners = np.array(
        [result[0, 0], result[0, -1], result[-1, -1], result[-1, 0]]
    )

    np.testing.assert_allclose(result_corners, expected_corners, atol=1e-9)
    check_grid(result)


def test_nonsevere_gate_is_exact_anchor_not_resampled_identity():
    mask, anchor = rectangle()
    result = boundary_variants(mask, anchor)["boundary-gated"]

    np.testing.assert_array_equal(result["xy"], anchor)
    assert result["xy"].shape == anchor.shape
    assert not result["geometry_diagnostics"]["boundary_used"]


def test_severe_background_triggers_explicit_boundary_field():
    mask, _ = rectangle()
    anchor = unit_grid(GRID_HW) * 319
    result = boundary_variants(mask, anchor)["boundary-gated"]

    assert result["geometry_diagnostics"]["boundary_used"]
    assert (
        result["geometry_diagnostics"]["result_mask_agreement"][
            "sampled_paper_fraction"
        ]
        > 0.99
    )
    check_grid(result["xy"])


def test_invalid_new_interior_is_retained_and_not_accepted():
    mask, _ = rectangle()
    uv = unit_grid(GRID_HW)
    anchor = uv * 319
    anchor[..., 0] += (
        0.3 * 319 * np.sin(np.pi * uv[..., 0]) * np.sin(np.pi * uv[..., 1])
    )
    check_grid(anchor)
    results = boundary_variants(mask, anchor)
    result = results["boundary-model"]

    assert result["geometry_diagnostics"]["model_proposal_failure"]
    assert not result["geometry_diagnostics"]["interior_residual_used"]
    np.testing.assert_array_equal(result["xy"], results["boundary-coons"]["xy"])
    with pytest.raises(ValueError, match="folded"):
        check_grid(result["proposal"])


def test_nonquadrilateral_foreground_has_explicit_exact_fallback():
    _, anchor = rectangle()
    mask = np.zeros((320, 320), np.uint8)
    cv2.circle(mask, (160, 160), 100, 255, -1)
    results = boundary_variants(mask, anchor)

    for result in results.values():
        np.testing.assert_array_equal(result["xy"], anchor)
        assert not result["geometry_diagnostics"]["boundary_used"]
        assert "boundary_fallback" in result["geometry_diagnostics"]


def test_mismatched_curve_joints_rejected():
    with pytest.raises(ValueError, match="endpoints"):
        coons_patch(
            np.array([[0, 0], [1, 0]]),
            np.array([[0, 1], [1, 1]]),
            np.array([[0, 0], [0, 1]]),
            np.array([[2, 0], [1, 1]]),
        )


def test_empty_mask_is_undefined_agreement_and_exact_fallback():
    _, anchor = rectangle()
    mask = np.zeros((320, 320), np.uint8)
    results = boundary_variants(mask, anchor)

    for result in results.values():
        np.testing.assert_array_equal(result["xy"], anchor)
        diagnostics = result["geometry_diagnostics"]
        assert diagnostics["anchor_mask_agreement"]["mask_footprint_iou"] is None
        assert "Empty predicted foreground" in diagnostics["boundary_fallback"]
