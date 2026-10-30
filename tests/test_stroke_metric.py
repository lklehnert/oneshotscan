import cv2
import numpy as np
import pytest

from oneshotscan.geometry.stroke_metric import detect_stroke_rays


def test_dark_bar_has_opposing_gradients_and_measured_width():
    image = np.full((100, 120, 3), 0.95, np.float32)
    image[15:85, 50:58] = 0.05
    rays = detect_stroke_rays(image)
    keep = (rays.start_xy[:, 1] > 20) & (rays.start_xy[:, 1] < 80)
    widths = np.linalg.norm(rays.end_xy[keep] - rays.start_xy[keep], axis=-1)
    assert len(widths) > 40
    np.testing.assert_allclose(np.median(widths), 8, atol=1)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    start = rays.start_xy[keep].astype(int)
    end = rays.end_xy[keep].astype(int)
    assert (gx[start[:, 1], start[:, 0]] * gx[end[:, 1], end[:, 0]] < 0).all()


def test_blank_photo_has_no_fabricated_stroke_observations():
    rays = detect_stroke_rays(np.full((100, 120, 3), 0.9, np.float32))
    assert rays.start_xy.shape == (0, 2)
    assert rays.confidence.shape == (0,)


@pytest.mark.parametrize("maximum_width", [1, 129])
def test_invalid_width_is_rejected(maximum_width):
    with pytest.raises(ValueError):
        detect_stroke_rays(np.zeros((100, 120, 3)), maximum_width=maximum_width)
