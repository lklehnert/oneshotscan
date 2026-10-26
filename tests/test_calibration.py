import numpy as np
import pytest

from oneshotscan.geometry.calibration import (
    resize_intrinsics,
    rotate_intrinsics,
    uvdoc_intrinsics,
)


def calibration():
    return np.array([[700.0, 0, 319.2], [0, 710.0, 239.7], [0, 0, 1]])


def test_resize_keeps_integer_center_camera_rays():
    original = calibration()
    resized = resize_intrinsics(original, (480, 640), (300, 200))
    points = np.array([[120.5, 91.2, 1], [319.2, 239.7, 1]])
    transformed = points.copy()
    transformed[:, :2] = (points[:, :2] + 0.5) * [200 / 640, 300 / 480] - 0.5
    rays = np.linalg.solve(original, points.T)
    actual = np.linalg.solve(resized, transformed.T)

    np.testing.assert_allclose(actual, rays, atol=1e-12)
    np.testing.assert_array_equal(original, calibration())


def test_quarter_turn_preserves_3d_angles_and_has_correct_direction():
    original = calibration()
    point = np.array([120.0, 91.0, 1])
    rotated, shape = rotate_intrinsics(original, (480, 640), 1)
    new_point = np.array([point[1], 639 - point[0], 1])
    ray = np.linalg.solve(original, point)
    actual = np.linalg.solve(rotated, new_point)

    assert shape == (640, 480)
    np.testing.assert_allclose(actual, [ray[1], -ray[0], ray[2]], atol=1e-12)
    recovered, shape = rotate_intrinsics(rotated, shape, 3)
    np.testing.assert_allclose(recovered, original, atol=1e-12)
    assert shape == (480, 640)
    clockwise, shape = rotate_intrinsics(original, (480, 640), -1)
    np.testing.assert_allclose(clockwise[:2, 2], [479 - 239.7, 319.2])


def test_uvdoc_metadata_maps_sensor_clockwise_to_saved_portrait():
    metadata = {
        "cam": {
            "intrinsics": {
                "fx": 700,
                "fy": 710,
                "ppx": 319.2,
                "ppy": 239.7,
                "height": 480,
                "width": 640,
                "distorsion": {"model": "distortion.none", "coeffs": [0] * 5},
            }
        }
    }
    actual = uvdoc_intrinsics(metadata, (640, 480))
    expected = np.array([[710, 0, 479 - 239.7], [0, 700, 319.2], [0, 0, 1]])
    np.testing.assert_allclose(actual, expected)
    metadata["cam"]["intrinsics"]["distorsion"]["coeffs"][0] = 0.1

    with pytest.raises(ValueError, match="undistorted"):
        uvdoc_intrinsics(metadata, (640, 480))


def test_calibration_does_not_change_validation_photo_or_labels():
    from pathlib import Path

    pytest.importorskip("torch")
    from oneshotscan.data.rgb_data import RGBPages

    manifest = Path("data/oneshotscan-rgb-doc3d-v3/manifest.json")

    if not manifest.is_file():
        pytest.skip("The optional UVDoc development corpus is not installed")

    pages = RGBPages(manifest, "validation")
    ordinary = pages.composition(0)
    calibrated = pages.composition(0, intrinsics=calibration())

    for first, second in zip(ordinary, calibrated[:3], strict=True):
        np.testing.assert_array_equal(first, second)

    assert calibrated[3].shape == (3, 3)
    assert np.linalg.det(calibrated[3]) > 0
