import cv2
import numpy as np
import pytest

pytest.importorskip("torch")

from oneshotscan.markers.coded_reference import detect_coded_references
from oneshotscan.markers.coded_synthesis import overlay_reference_codes
from oneshotscan.markers.robustness import degrade_marker_image, erase_reference_ids


def coded_image():
    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    grid = np.stack((24 + 8 * column, 24 + 8 * row), axis=-1).astype(float)
    image = np.empty((760, 540, 3), dtype=np.float32)
    image[:] = [0.02, 0.18, 0.8]

    for point in grid.reshape(-1, 2).astype(int):
        cv2.circle(image, tuple(point), 1, (0.10, 0.65, 0.95), -1)

    return overlay_reference_codes(image, grid)[0]


@pytest.mark.parametrize(
    "condition,expected",
    [("two-codes", [0, 2]), ("one-code", [0]), ("no-codes", []), ("blank", [])],
)
def test_degradations_remove_reference_ids_from_pixels(condition, expected):
    image = coded_image()
    original = image.copy()
    result = degrade_marker_image(image, condition)
    identifiers = [anchor.identifier for anchor in detect_coded_references(result)]

    assert identifiers == expected
    assert result.shape == image.shape
    assert result.min() >= 0 and result.max() <= 1
    np.testing.assert_array_equal(image, original)


def test_reference_erasure_preserves_every_pixel_outside_its_mask():
    image = coded_image()
    anchors = detect_coded_references(image)
    erased, mask = erase_reference_ids(image, anchors, {0, 3})

    assert mask.any()
    np.testing.assert_array_equal(erased[~mask], image[~mask])
    assert [anchor.identifier for anchor in detect_coded_references(erased)] == [1, 2]


def test_blur_gain_remains_bounded_and_unknown_conditions_are_rejected():
    image = coded_image()
    result = degrade_marker_image(image, "blur-gain")

    assert np.isfinite(result).all()
    assert result.min() >= 0 and result.max() <= 1

    with pytest.raises(ValueError, match="Unknown"):
        degrade_marker_image(image, "unregistered-condition")
