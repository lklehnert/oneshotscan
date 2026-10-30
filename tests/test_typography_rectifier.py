import numpy as np
import pytest

from oneshotscan.geometry.typography_rectifier import (
    contour_lattice,
    detect_contrast_page,
    rectification_candidate,
    typography_warp,
)


def rectangular_contour():
    top = np.column_stack((np.arange(20, 181), np.full(161, 15)))
    right = np.column_stack((np.full(110, 180), np.arange(16, 126)))
    bottom = np.column_stack((np.arange(179, 19, -1), np.full(160, 125)))
    left = np.column_stack((np.full(109, 20), np.arange(124, 15, -1)))
    return np.concatenate((top, right, bottom, left)).astype(float)


def test_contour_lattice_preserves_complete_rectangular_edges():
    contour = rectangular_contour()
    grid, ratio, corners = contour_lattice(contour, grid_hw=(17, 13))
    assert ratio == pytest.approx(160 / 110)
    np.testing.assert_allclose(grid[0, :, 1], 15)
    np.testing.assert_allclose(grid[-1, :, 1], 125)
    np.testing.assert_allclose(grid[:, 0, 0], 20)
    np.testing.assert_allclose(grid[:, -1, 0], 180)
    np.testing.assert_allclose(corners, [[20, 15], [180, 15], [180, 125], [20, 125]])


def test_font_warp_cannot_trim_or_pad_any_page_boundary():
    grid, _, _ = contour_lattice(rectangular_contour())
    coefficients = np.zeros(8)
    coefficients[0] = 0.025
    deformed = typography_warp(grid, coefficients)
    np.testing.assert_array_equal(deformed[[0, -1]], grid[[0, -1]])
    np.testing.assert_array_equal(deformed[:, [0, -1]], grid[:, [0, -1]])
    assert np.max(np.abs(deformed - grid)) > 1
    np.testing.assert_allclose(typography_warp(grid, np.zeros(8)), grid, atol=1e-10)


def test_rgb_contrast_detection_requires_no_geometry_inputs():
    photo = np.full((160, 220, 3), 0.15, dtype=np.float32)
    photo[15:126, 20:181] = 0.9
    grid, ratio, mask, diagnostics = detect_contrast_page(photo)
    assert grid.shape == (89, 61, 2)
    assert 1 < ratio < 2
    assert mask[60, 80]
    assert not mask[0, 0]
    assert len(diagnostics["corner_source_xy"]) == 4
    candidate, mapping = rectification_candidate(photo, grid, ratio, long_edge=220)
    assert mapping.shape == (*candidate.shape[:2], 2)
    assert candidate.max() <= 1


def test_no_contrast_is_an_explicit_rejection():
    with pytest.raises(ValueError, match="complete page contour"):
        detect_contrast_page(np.full((100, 120, 3), 0.5, dtype=np.float32))


def test_incomplete_warp_support_is_rejected():
    grid, _, _ = contour_lattice(rectangular_contour())
    coefficients = np.zeros(8)
    coefficients[0] = 1

    with pytest.raises(ValueError):
        typography_warp(grid, coefficients)
