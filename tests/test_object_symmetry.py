import builtins

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.object_symmetry import (
    half_turn_error,
    score_transferred_objects,
    select_symmetry_objects,
)


def contour():
    phase = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    return np.stack((8 * np.cos(phase), 5 * np.sin(phase)), axis=-1)


def test_half_turn_measure_is_zero_for_a_non_circular_centrally_symmetric_object():
    points = contour()
    points[:, 0] += 2 * np.sin(3 * np.linspace(0, 2 * np.pi, 160, endpoint=False))
    assert half_turn_error(points) < 1e-12


def test_measure_is_affine_invariant_even_for_an_asymmetric_outline():
    points = contour()
    points[:, 0] += 0.3 * points[:, 1] ** 2
    transformed = points @ np.array([[2, 0.5], [-0.3, 0.6]]).T + [100, -50]
    assert half_turn_error(points) > 0.1
    np.testing.assert_allclose(
        half_turn_error(points), half_turn_error(transformed), atol=1e-12
    )


def test_nonlinear_deformation_of_a_symmetric_shape_is_detected():
    points = contour()
    deformed = points.copy()
    deformed[:, 0] += 0.05 * deformed[:, 1] ** 2
    assert half_turn_error(deformed) > half_turn_error(points) + 0.02


def test_rgb_selection_freezes_actual_component_contours_without_templates():
    image = np.full((200, 300, 3), 0.9, dtype=np.float32)
    cv2.ellipse(image, (80, 90), (15, 10), 20, 0, 360, (0.1, 0.1, 0.1), 3)
    objects = select_symmetry_objects(image)
    assert len(objects) == 1
    assert objects[0].source_radius_px > 10
    np.testing.assert_allclose(objects[0].source_center_xy, [80, 90], atol=1)


def test_source_mask_filter_does_not_use_candidate_geometry():
    image = np.full((200, 300, 3), 0.9, dtype=np.float32)
    cv2.circle(image, (80, 90), 12, (0.1, 0.1, 0.1), 2)
    assert len(select_symmetry_objects(image, page_mask=np.zeros((200, 300)))) == 0


def test_unsupported_contours_are_retained_in_the_result():
    image = np.full((200, 300, 3), 0.9, dtype=np.float32)
    cv2.circle(image, (80, 90), 12, (0.1, 0.1, 0.1), 2)
    objects = select_symmetry_objects(image)

    def unsupported(points):
        return points, np.zeros(len(points), dtype=bool)

    scores, support = score_transferred_objects(objects, unsupported)
    assert len(scores) == len(objects) == 1
    assert np.isnan(scores[0]) and not support[0]


@pytest.mark.parametrize(
    "points", [np.ones((10, 2)), np.zeros((7, 2)), np.full((10, 2), np.nan)]
)
def test_invalid_or_collapsed_contours_are_unsupported(points):
    with pytest.raises(ValueError):
        half_turn_error(points)


def test_no_learning_runtime_is_needed_by_the_weight_free_score(monkeypatch):
    original = builtins.__import__

    def checked(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "tensorflow", "onnxruntime", "transformers"}:
            raise AssertionError("The symmetry cue requested a learning runtime")

        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked)
    assert half_turn_error(contour()) < 1e-12
