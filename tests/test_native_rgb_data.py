from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.geometry.calibration import rotate_intrinsics
from oneshotscan.data.io import write_rgb
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.data.native_rgb_data import (
    native_source_hw,
    native_validation_composition,
)
from oneshotscan.data.rgb_data import INPUT_HW, file_hash


def pages(tmp_path):
    row, column = np.mgrid[:96, :64]
    blank = np.stack((column % 2, row % 2, (row + column) % 2), axis=-1)
    path = tmp_path / "sample.png"
    write_rgb(path, 0.7 + 0.1 * blank)
    xy = GridSpec(9, 7).uv().reshape(9, 7, 2) * [140, 180] + [90, 70]
    texture = np.full((120, 80, 3), 0.8, dtype=np.float32)
    dataset = SimpleNamespace(
        split="validation",
        samples=[{"xy": xy}],
        entries=[
            {
                "id": "sample",
                "source_dataset": "uvdoc-raw",
                "source_rgb_sha256": file_hash(path),
            }
        ],
        texture_pixels=[texture],
        textures=[{"sha256": "test-texture-fixture"}],
    )
    return dataset, xy


def test_native_composition_preserves_resolution_and_camera_coordinates(tmp_path):
    dataset, xy = pages(tmp_path)
    calibration = np.array([[90, 0, 31.5], [0, 91, 47.5], [0, 0, 1]])
    image, mask, predicted_xy, camera, receipt = native_validation_composition(
        dataset, 0, tmp_path, intrinsics=calibration
    )
    turns = receipt["quarter_turns_ccw"]
    expected_camera, expected_hw = rotate_intrinsics(calibration, (96, 64), turns)
    transform = np.asarray(receipt["affine"])
    expected_xy = resize_points(xy, INPUT_HW, (96, 64))
    height, width = 96, 64

    for _ in range(turns):
        expected_xy = np.stack(
            (expected_xy[..., 1], width - 1 - expected_xy[..., 0]), axis=-1
        )
        height, width = width, height

    expected_xy = expected_xy @ transform[:, :2].T + transform[:, 2]
    assert image.shape == (*expected_hw, 3)
    assert mask.shape == expected_hw
    assert native_source_hw(dataset, 0, tmp_path) == (96, 64)
    np.testing.assert_allclose(predicted_xy, expected_xy)
    np.testing.assert_allclose(
        camera, np.vstack((transform, [0, 0, 1])) @ expected_camera
    )
    assert receipt["source_rgb_hw"] == [96, 64]
    assert not receipt["pixels_upscaled_from_320_composition"]
    assert np.isfinite(image).all()
    assert mask.sum() > 50

    repeated = native_validation_composition(dataset, 0, tmp_path)
    np.testing.assert_array_equal(repeated[0], image)
    np.testing.assert_array_equal(repeated[2], predicted_xy)


def test_native_compositions_reject_modified_capture_or_other_dataset(tmp_path):
    dataset, _ = pages(tmp_path)
    dataset.entries[0]["source_rgb_sha256"] = "changed"

    with pytest.raises(ValueError, match="differs"):
        native_source_hw(dataset, 0, tmp_path)

    dataset.entries[0]["source_dataset"] = "doc3d"

    with pytest.raises(ValueError, match="held-out UVDoc"):
        native_source_hw(dataset, 0, tmp_path)

    dataset.entries[0]["source_dataset"] = "uvdoc-raw"
    dataset.split = "train"

    with pytest.raises(ValueError, match="held-out UVDoc"):
        native_source_hw(dataset, 0, tmp_path)


def test_native_capture_protocol_preserves_equal_pixel_scales(tmp_path):
    dataset, _ = pages(tmp_path)
    image, mask, xy, receipt = native_validation_composition(
        dataset, 0, tmp_path, isotropic_augmentation=True
    )
    transform = np.asarray(receipt["affine"])
    assert receipt["isotropic_augmentation"]
    assert transform[0, 0] == transform[1, 1]
    assert transform[0, 1] == transform[1, 0] == 0
    assert mask.shape == image.shape[:2]
    assert np.isfinite(xy).all()
    repeated = native_validation_composition(
        dataset, 0, tmp_path, isotropic_augmentation=True
    )
    np.testing.assert_array_equal(image, repeated[0])
    assert not native_validation_composition(dataset, 0, tmp_path)[-1][
        "isotropic_augmentation"
    ]


def test_native_reference_is_scoring_only_and_preserves_capture_pixels(tmp_path):
    dataset, _ = pages(tmp_path)
    ordinary = native_validation_composition(
        dataset, 0, tmp_path, isotropic_augmentation=True
    )
    image, mask, xy, reference, receipt = native_validation_composition(
        dataset,
        0,
        tmp_path,
        isotropic_augmentation=True,
        return_reference=True,
    )
    np.testing.assert_array_equal(image, ordinary[0])
    np.testing.assert_array_equal(mask, ordinary[1])
    np.testing.assert_array_equal(xy, ordinary[2])
    assert receipt == ordinary[-1]
    support = reference["support"]
    assert support.dtype == np.bool_
    assert support.any()
    assert not reference["physical_albedo_reference"]
    assert not (support & (mask < 1 - 1e-6)).any()
    recovered = reference["target_rgb"] * reference["illumination_rgb"] / 0.97
    np.testing.assert_allclose(recovered[support], image[support], atol=1e-7)
    assert reference["target_rgb"].shape == image.shape
    assert reference["illumination_rgb"].shape == image.shape
