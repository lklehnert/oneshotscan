import cv2
import numpy as np
import pytest

from oneshotscan.geometry.equivariant_grid import uv_lattice
from research.raw_v3_projective.predictor import (
    ANALYSIS_HW,
    ProjectiveGridPredictor,
    analysis_homography,
    apply_homography,
    mask_quadrilateral,
)


def test_predicted_quad_source_convention_and_projective_roundtrip():
    corners = np.array([[30, 20], [170, 35], [150, 260], [15, 240]])
    mask = np.zeros((290, 200), np.uint8)
    cv2.fillConvexPoly(mask, corners, 1)
    quad = mask_quadrilateral(mask)
    np.testing.assert_array_equal(quad, corners)

    forward, inverse = analysis_homography(quad)
    expected = np.array([[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]])
    expected *= np.array(ANALYSIS_HW[::-1]) - 1
    np.testing.assert_allclose(apply_homography(quad, forward), expected, atol=3e-5)
    np.testing.assert_allclose(apply_homography(expected, inverse), quad, atol=3e-5)
    assert np.linalg.norm(forward[2, :2]) > 1e-5


@pytest.mark.parametrize("small", [False, True])
def test_empty_and_tiny_masks_reject(small):
    mask = np.zeros((100, 100), np.uint8)
    if small:
        mask[45:55, 45:55] = 1

    with pytest.raises(ValueError):
        mask_quadrilateral(mask)


def test_projective_horizon_rejects():
    matrix = np.eye(3)
    matrix[2] = [1, 0, -0.5]
    with pytest.raises(ValueError, match="horizon"):
        apply_homography(np.array([[0, 0], [1, 1]]), matrix)


class RectanglePredictor:
    checkpoint_sha256 = "synthetic-test-only"

    def predict_frame(self, photo):
        return {"xy": uv_lattice((7, 5)) * (np.array(photo.shape[1::-1]) - 1)}


class Foreground:
    def __init__(self, mask):
        self.mask = mask

    def predict(self, photo):
        return self.mask


def test_map_composes_to_original_and_never_modifies_photo():
    photo = np.random.default_rng(1).random((290, 200, 3)).astype(np.float32)
    untouched = photo.copy()
    mask = np.zeros(photo.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.array([[30, 20], [170, 35], [150, 260], [15, 240]]), 1)
    predictor = ProjectiveGridPredictor(
        RectanglePredictor(), Foreground(mask), multiple_views=False
    )
    result = predictor.predict_frame(photo)
    assert result["geometry_diagnostics"]["projective_used"]
    forward, inverse = analysis_homography(mask_quadrilateral(mask))
    expected = apply_homography(
        uv_lattice((7, 5)) * (np.array(ANALYSIS_HW[::-1]) - 1), inverse
    )
    np.testing.assert_allclose(result["xy"], expected)
    np.testing.assert_array_equal(photo, untouched)


def test_unusable_mask_returns_exact_existing_framed_fallback():
    photo = np.zeros((100, 80, 3), np.float32)
    predictor = ProjectiveGridPredictor(
        RectanglePredictor(), Foreground(np.zeros((100, 80), np.uint8))
    )
    expected = predictor.fallback.predict_frame(photo)
    result = predictor.predict_frame(photo)
    np.testing.assert_array_equal(result["xy"], expected["xy"])
    assert not result["geometry_diagnostics"]["projective_used"]
