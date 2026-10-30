import numpy as np
import pytest

from oneshotscan.geometry.glyph_support import (
    map_values_and_jacobians,
    track_glyph_boxes,
)


def affine_map(height=100, width=120):
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    return np.stack((2 * x + 13, 3 * y + 5), axis=-1).astype(float)


def test_affine_mapping_jacobians_are_exact():
    values, jacobians = map_values_and_jacobians(
        affine_map(), np.array([[10.3, 15.2], [119.0, 99.0]])
    )
    np.testing.assert_allclose(values, [[33.6, 50.6], [251, 302]])
    np.testing.assert_allclose(jacobians, np.tile(np.diag([2, 3]), (2, 1, 1)))


def test_tracking_removes_source_translation_from_glyph_comparison():
    reference = affine_map()
    candidate = reference + [4, -6]
    boxes = np.array([[30, 30, 10, 14], [60, 70, 12, 12]])
    tracked, residual = track_glyph_boxes(reference, candidate, boxes)
    np.testing.assert_array_equal(tracked[:, :2], boxes[:, :2] + [-2, 2])
    np.testing.assert_array_equal(tracked[:, 2:], boxes[:, 2:])
    assert residual < 1e-10


def test_tracking_preserves_source_centers_across_output_sizes():
    reference = affine_map()
    candidate = affine_map(199, 239)
    candidate = (candidate - [13, 5]) / 2 + [13, 5]
    boxes = np.array([[30, 30, 10, 14]])
    tracked, residual = track_glyph_boxes(reference, candidate, boxes)
    np.testing.assert_array_equal(tracked, boxes * 2)
    assert residual < 1e-10


def test_invalid_or_out_of_frame_support_is_not_dropped():
    with pytest.raises(ValueError):
        map_values_and_jacobians(affine_map(), np.array([[-1, 30]]))

    with pytest.raises(ValueError):
        track_glyph_boxes(affine_map(), affine_map() + [2000, 0], [[30, 30, 10, 14]])

    with pytest.raises(ValueError):
        track_glyph_boxes(affine_map(), affine_map(), [])
