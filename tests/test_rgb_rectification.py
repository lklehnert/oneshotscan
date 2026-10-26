import inspect

import numpy as np
import pytest

from oneshotscan.geometry.rgb_rectification import (
    automatic_output_shape,
    rectify_rgb,
    rgb_backward_map,
)
from oneshotscan.geometry.resample import resample


def page():
    y, x = np.mgrid[:201, :151]
    image = np.stack((x / 151, y / 201, np.full_like(x, 0.4, dtype=float)), axis=-1)
    mask = np.zeros((201, 151), dtype=bool)
    mask[20:181, 20:131] = True
    row, column = np.meshgrid(
        np.linspace(20, 180, 17), np.linspace(20, 130, 12), indexing="ij"
    )
    grid = np.stack((column, row), axis=-1)
    return image.astype(np.float32), {"mask": mask}, grid


def test_full_rgb_boundary_includes_every_side_and_filters_background():
    photo, boundary, grid = page()
    original = photo.copy()
    backward = rgb_backward_map(boundary, grid, (321, 221))
    first = resample(photo, backward)
    changed = photo.copy()
    changed[~boundary["mask"]] = [1, 0, 1]
    second = resample(changed, backward)

    assert backward.diagnostics["predicted_mask_footprint_coverage"] == 1
    assert not backward.diagnostics["marker_channel_used"]
    assert first.valid.all()
    np.testing.assert_array_equal(first.image, second.image)
    np.testing.assert_array_equal(photo, original)
    assert backward.xy[0, :, 1].max() < 20
    assert backward.xy[-1, :, 1].min() > 180
    assert backward.xy[:, 0, 0].max() < 20
    assert backward.xy[:, -1, 0].min() > 130


def test_aspect_controls_landscape_portrait_and_custom_proportions():
    photo, boundary, grid = page()

    for ratio in (210 / 297, 8.5 / 14, 17 / 11, 2.1):
        shape = automatic_output_shape(ratio, grid)
        assert abs((shape[1] - 1) / (shape[0] - 1) - ratio) < 0.02

    restored = rectify_rgb(photo, boundary, {"xy": grid}, 110 / 160)
    assert not restored.diagnostics["content_generation"]
    assert restored.result.valid.all()
    assert restored.backward.source_mask is boundary["mask"]


def test_truncated_or_inconsistent_boundary_fails_without_cropped_substitute():
    _, boundary, grid = page()
    boundary["mask"][0, 20:30] = True

    with pytest.raises(ValueError, match="visible margins"):
        rgb_backward_map(boundary, grid, (161, 111))

    for ratio in (np.nan, 0, 7):
        with pytest.raises(ValueError, match="aspect"):
            automatic_output_shape(ratio, grid)


def test_public_capture_method_only_accepts_photo_and_intrinsics():
    pytest.importorskip("torch")
    from oneshotscan.pipeline.scanner import GeometryScanner

    assert list(inspect.signature(GeometryScanner.scan).parameters) == [
        "self",
        "photo",
        "intrinsics",
    ]
