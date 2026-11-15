"""Synthetic coordinate, unchanged-safety and predicted-mask diagnostic tests."""

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import check_grid, render_raw, sample_grid
from research.geo_transformer_v4.predictor import align_to_predicted_anchor
from scripts.compare_raw_v4_geotr_coarse import (
    coarse_map,
    jacobian_statistics,
    localization,
    mask_boundary,
    overlay,
    persist_map,
    source_to_mask,
)


@pytest.mark.parametrize("shape", [(7, 13), (26, 17), (288, 288)])
def test_native_half_center_to_endpoint_algebra(shape):
    height, width = shape
    y, x = np.mgrid[:height, :width]
    field = np.stack([x + 2 * y, 3 * x - y], axis=-1).astype(float)
    uv = uv_lattice((9, 6))
    converted = (uv * [width - 1, height - 1] + 0.5) / [width, height]
    indices = converted * [width, height] - 0.5
    expected_indices = uv * [width - 1, height - 1]
    np.testing.assert_allclose(indices, expected_indices, atol=1e-13)
    expected = np.stack(
        [indices[..., 0] + 2 * indices[..., 1], 3 * indices[..., 0] - indices[..., 1]],
        axis=-1,
    )
    actual = sample_grid(field, uv, alignment="opencv", output_hw=shape)
    np.testing.assert_allclose(actual, expected, atol=5e-13)
    np.testing.assert_array_equal(actual[0, 0], field[0, 0])
    np.testing.assert_array_equal(actual[-1, -1], field[-1, -1])


def test_coarse_coordinates_match_independent_native_endpoint_lookup():
    rng = np.random.default_rng(4)
    analysis = rng.uniform(0, 286.8, (288, 288, 2)).astype(np.float32)
    height, width = 71, 93
    native = cv2.resize((2 * (analysis / 286.8) - 1) * 0.99, (width, height))
    native = cv2.blur(native, (3, 3))
    uv = uv_lattice((45, 31))
    xy = uv * [width - 1, height - 1]
    x, y = xy[..., 0], xy[..., 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    a, b = (x - x0)[..., None], (y - y0)[..., None]
    values = (
        (1 - a) * (1 - b) * native[y0, x0]
        + a * (1 - b) * native[y0, x1]
        + (1 - a) * b * native[y1, x0]
        + a * b * native[y1, x1]
    )
    expected = (values + 1) * 0.5 * [width - 1, height - 1]
    np.testing.assert_allclose(
        coarse_map(analysis, (height, width)), expected, atol=2e-12
    )


def test_published_constant_coordinate_convention_and_validation():
    analysis = np.full((288, 288, 2), 143.4, dtype=np.float32)
    expected = np.broadcast_to([62, 41], (45, 31, 2))
    np.testing.assert_allclose(coarse_map(analysis, (83, 125)), expected, atol=1e-5)
    with pytest.raises(ValueError, match="finite"):
        coarse_map(np.full((288, 288, 2), np.nan), (83, 125))
    with pytest.raises(ValueError, match="dimensions"):
        coarse_map(analysis, (1, 125))


def test_four_corner_guard_never_drops_negative_cells():
    grid = uv_lattice((45, 31)) * [100, 200]
    assert jacobian_statistics(grid)["unsafe_cells"] == 0
    check_grid(grid)
    grid[20, 10] = grid[19, 9] - [50, 50]
    diagnostic = jacobian_statistics(grid)
    assert diagnostic["unsafe_cells"] > 0
    assert diagnostic["cells"] == 44 * 30
    with pytest.raises(ValueError, match="folded"):
        check_grid(grid)


def test_predicted_registration_preserves_cells_up_to_axis_exchange():
    grid = uv_lattice((45, 31)) * [100, 200]
    anchor = np.rot90(grid, 1).copy()
    registered, diagnostic = align_to_predicted_anchor(grid, anchor)
    np.testing.assert_array_equal(registered, anchor)
    assert registered.shape == (31, 45, 2)
    assert diagnostic["predicted_anchor_c4_turns_ccw"] == 1
    assert len(diagnostic["mean_distance_to_predicted_anchor_px"]) == 4
    assert diagnostic["annotation_or_reference_used"] is False
    assert jacobian_statistics(registered)["unsafe_cells"] == 0


def test_source_mask_pixel_center_conversion():
    xy = np.array([[0, 0], [199, 99]], dtype=float)
    expected = (xy + 0.5) * [288 / 200, 288 / 100] - 0.5
    np.testing.assert_array_equal(source_to_mask(xy, (100, 200)), expected)


def test_mask_boundary_empty_and_zero_border():
    foreground, boundary = mask_boundary(np.ones((288, 288), dtype=np.float32))
    assert foreground.all()
    assert boundary.sum() == 4 * 288 - 4
    assert not boundary[1:-1, 1:-1].any()
    assert not mask_boundary(np.zeros((288, 288), dtype=np.float32))[1].any()


def test_localization_reports_background_not_only_photo_bounds():
    probability = np.zeros((288, 288), dtype=np.float32)
    probability[72:216, 72:216] = 1
    grid = uv_lattice((45, 31)) * [287, 287]
    report = localization(grid, "endpoints", probability, (288, 288), (1200, 1200))
    assert report["predicted_mask_not_ground_truth"] is True
    assert report["interior"]["photo_support_fraction"] == 1
    assert 0.2 < report["interior"]["predicted_foreground_fraction"] < 0.3
    assert report["polygon"]["enclosed_predicted_foreground_recall"] == 1
    assert report["polygon"]["enclosed_background_fraction"] == 0.75
    assert report["edges"]["top"]["predicted_foreground_fraction"] == 0
    assert report["edges"]["top"]["mean_predicted_boundary_distance_mask_px"] > 70


def test_empty_mask_is_not_successful_zero_boundary_distance():
    grid = uv_lattice((45, 31)) * [287, 287]
    report = localization(
        grid, "endpoints", np.zeros((288, 288), np.float32), (288, 288), (1200, 1200)
    )
    assert report["polygon"]["enclosed_predicted_foreground_recall"] is None
    assert report["edges"]["top"]["boundary_distance_samples"] == 0
    assert report["edges"]["top"]["mean_predicted_boundary_distance_mask_px"] is None


def test_outside_photo_not_hidden_by_clamped_mask_lookup():
    grid = uv_lattice((45, 31)) * [287, 287] + [1000, 0]
    report = localization(
        grid, "endpoints", np.ones((288, 288), np.float32), (288, 288), (1200, 1200)
    )
    assert report["interior"]["photo_support_fraction"] == 0
    assert report["interior"]["mean_predicted_foreground_probability"] == 0
    assert report["edges"]["top"]["boundary_distance_samples"] == 0


def test_coarse_scan_samples_original_rgb_with_independent_affine_oracle():
    height, width = 29, 43
    y, x = np.mgrid[:height, :width]
    photo = np.stack([x / width, y / height, (x + y) / (width + height)], axis=-1)
    photo = photo.astype(np.float32)
    analysis = uv_lattice((288, 288)).astype(np.float32) * 286.8
    grid = coarse_map(analysis, (height, width))
    image, valid = render_raw(photo, grid, (23, 37))
    queries = sample_grid(grid, uv_lattice((23, 37)))
    expected = np.stack(
        [
            queries[..., 0] / width,
            queries[..., 1] / height,
            (queries[..., 0] + queries[..., 1]) / (width + height),
        ],
        axis=-1,
    )
    assert valid.all()
    np.testing.assert_allclose(image, expected, atol=7e-8)


def test_rejected_proposal_is_retained_without_scan(tmp_path):
    grid = uv_lattice((45, 31)) * [100, 200]
    grid[20, 10] = grid[19, 9] - [50, 50]
    target = tmp_path / "rejected"
    photo = np.zeros((201, 101, 3), dtype=np.float32)
    failure = persist_map(target, photo, grid, "endpoints", True)
    assert "folded" in failure
    assert not (target / "scan.png").exists()
    with np.load(target / "backward-map.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["xy"], grid)
        np.testing.assert_array_equal(saved["output_hw"], [0, 0])


def test_diagnostic_overlay_accepts_strided_grid_columns(tmp_path):
    photo = np.zeros((101, 201, 3), dtype=np.float32)
    grid = uv_lattice((45, 31)) * [200, 100]
    probability = np.ones((288, 288), dtype=np.float32)
    target = tmp_path / "overlay.png"
    overlay(target, photo, grid, probability)
    assert target.is_file()
    image = cv2.imread(str(target))
    assert image.shape == photo.shape
    assert image.max() > 0
