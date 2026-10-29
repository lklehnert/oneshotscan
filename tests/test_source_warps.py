"""Image-plane augmentation preserves source labels and the complete page."""

import inspect
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import oneshotscan.data.foreground as foreground_module
from oneshotscan.data.foreground import ForegroundPages
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.data.source_warps import (
    HingeShear,
    SourceImageWarp,
    augment_composition,
    perspective_points,
    remap_composition,
    sample_source_warp,
    validate_policy,
)
from oneshotscan.geometry.map_training import train_geometry


def page_arrays(height=96, width=96):
    vertical, horizontal = np.mgrid[:height, :width]
    unit = np.stack((horizontal / width, vertical / height), axis=-1)
    mask = ((unit > 0.2) & (unit < 0.8)).all(axis=-1).astype(np.float32)
    image = np.concatenate((unit, np.ones((height, width, 1)) * 0.4), axis=-1)
    rows, columns = np.meshgrid(
        np.linspace(0.25, 0.75, 7), np.linspace(0.25, 0.75, 5), indexing="ij"
    )
    xy = np.stack((columns * width, rows * height), axis=-1).astype(np.float32)
    geometry = {"material_uv": unit.astype(np.float32), "support": mask.copy()}

    return image.astype(np.float32), mask, xy, geometry


def bare_pages(policy="none", seed=32):
    image, mask, xy, _ = page_arrays()
    pages = RGBPages.__new__(RGBPages)
    pages.source_warp = policy
    pages.split = "train"
    pages.rng = np.random.default_rng(seed)
    pages.input_hw = mask.shape
    pages.entries = [{"source_dataset": "doc3d"}]
    pages.samples = [
        {
            "rgb": np.rint(image * 255).astype(np.uint8),
            "visible": mask.astype(bool),
            "xy": xy,
            "material_uv": image[..., :2],
        }
    ]

    return pages


@pytest.mark.parametrize("policy", ["projective", "projective-hinges"])
@pytest.mark.parametrize("shape", [(96, 96), (72, 96), (96, 72)])
def test_warp_inverse_orientation_and_complete_foreground(policy, shape):
    image, mask, xy, geometry = page_arrays(*shape)
    originals = [value.copy() for value in (image, mask, xy)]
    rng = np.random.default_rng(437)
    vertical, horizontal = np.nonzero(mask)
    scale = np.array(shape[::-1])
    foreground = np.column_stack((horizontal, vertical)) / scale

    for _ in range(12):
        warp = sample_source_warp(mask, xy, rng, policy)
        transformed = warp.forward(foreground)
        np.testing.assert_allclose(warp.inverse(transformed), foreground, atol=1e-12)
        assert transformed.min() >= 0.009
        assert transformed.max() <= 0.991
        assert np.isfinite(warp.forward(xy / scale)).all()

        step = 1e-6
        location = np.array([[0.4, 0.6], [0.7, 0.3]])
        dx = (warp.forward(location + [step, 0]) - warp.forward(location)) / step
        dy = (warp.forward(location + [0, step]) - warp.forward(location)) / step
        assert np.all(dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0] > 0)

    for original, value in zip(originals, (image, mask, xy)):
        np.testing.assert_array_equal(original, value)


def test_hinge_preserves_position_continuity_and_allows_derivative_jump():
    hinge = HingeShear(np.array([1.0, 0.0]), offset=0.0, slope=0.4)
    points = np.array([[0.3, 0.5], [0.5, 0.5], [0.7, 0.5]])
    transformed = hinge.apply(points)
    np.testing.assert_allclose(hinge.apply(transformed, inverse=True), points)
    np.testing.assert_allclose(transformed[1], points[1])
    assert transformed[0, 1] == pytest.approx(transformed[2, 1])
    assert transformed[0, 1] > transformed[1, 1]


def test_warped_rgb_and_material_labels_use_same_inverse_map():
    image, mask, xy, geometry = page_arrays()
    warp = sample_source_warp(mask, xy, np.random.default_rng(3), "projective-hinges")
    transformed, transformed_mask, transformed_xy, labels = remap_composition(
        image, mask, xy, geometry, warp
    )
    accepted = labels["support"]
    np.testing.assert_array_equal(accepted.dtype, np.dtype(bool))
    np.testing.assert_allclose(
        transformed[accepted, :2], labels["material_uv"][accepted]
    )
    np.testing.assert_allclose(transformed_mask[accepted], 1, atol=1e-6)

    scale = np.array(mask.shape[::-1])
    expected_xy = warp.forward(xy / scale) * scale
    np.testing.assert_allclose(transformed_xy, expected_xy, atol=1e-5)
    recovered = cv2.remap(
        transformed[..., :2],
        transformed_xy[..., 0],
        transformed_xy[..., 1],
        cv2.INTER_LINEAR,
    )
    np.testing.assert_allclose(recovered, xy / scale, atol=0.002)
    assert transformed.dtype == image.dtype
    assert transformed.shape == image.shape


def test_optional_geometry_and_seed_reproducibility():
    image, mask, xy, _ = page_arrays()
    first = augment_composition(
        image, mask, xy, None, np.random.default_rng(9), "projective"
    )
    second = augment_composition(
        image, mask, xy, None, np.random.default_rng(9), "projective"
    )
    assert first[-1] is None

    for left, right in zip(first[:-1], second[:-1]):
        np.testing.assert_array_equal(left, right)


def test_composition_default_and_active_policy_are_reproducible():
    left, right = bare_pages(), bare_pages()

    for first, second in zip(left.composition(0), right.composition(0)):
        np.testing.assert_array_equal(first, second)

    first = bare_pages("projective-hinges").composition(0, return_geometry=True)
    second = bare_pages("projective-hinges").composition(0, return_geometry=True)

    for left_value, right_value in zip(first[:3], second[:3]):
        np.testing.assert_array_equal(left_value, right_value)

    for key in first[-1]:
        np.testing.assert_array_equal(first[-1][key], second[-1][key])

    assert not np.array_equal(first[0], bare_pages().composition(0)[0])
    assert inspect.signature(train_geometry).parameters["source_warp"].default == "none"


@pytest.mark.parametrize(
    "keyword", [{"return_reference": True}, {"intrinsics": np.eye(3)}]
)
def test_active_policy_rejects_photometric_or_calibration_contract(keyword):
    with pytest.raises(ValueError, match="reference or camera"):
        bare_pages("projective").composition(0, **keyword)


@pytest.mark.parametrize("policy", ["projective", "projective-hinges"])
def test_held_out_split_rejects_source_warps_before_file_access(policy):
    with pytest.raises(ValueError, match="training split"):
        RGBPages("does-not-exist.json", "validation", source_warp=policy)

    with pytest.raises(ValueError, match="training split"):
        ForegroundPages(
            "does-not-exist.json",
            "validation",
            boundary_checkpoint="unused",
            source_warp=policy,
        )


def test_foreground_forwards_opt_in_policy(monkeypatch):
    arguments = {}

    def pages(*args, **kwargs):
        arguments.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(foreground_module, "RGBPages", pages)
    ForegroundPages("unused", "train", source_warp="projective-hinges")
    assert arguments["source_warp"] == "projective-hinges"


def test_unknown_policy_fails_before_gpu_or_output_access(tmp_path, monkeypatch):
    def unexpected_cuda_probe():
        raise AssertionError("Policy validation must precede GPU access")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda_probe)

    with pytest.raises(ValueError, match="Unknown source-image"):
        train_geometry(
            "unused", "unused", "unused", tmp_path / "output", source_warp="bad"
        )

    assert not (tmp_path / "output").exists()
    validate_policy("none", "validation")


def test_invalid_projective_coordinates_and_empty_foreground_are_rejected():
    with pytest.raises(ValueError, match="pole"):
        perspective_points(np.array([[0, 0]]), np.zeros((3, 3)))

    image, mask, xy, _ = page_arrays()

    with pytest.raises(ValueError, match="visible foreground"):
        sample_source_warp(
            np.zeros_like(mask), xy, np.random.default_rng(3), "projective"
        )

    identity = SourceImageWarp(np.eye(3), (), np.eye(3))
    restored = remap_composition(image, mask, xy, None, identity)
    np.testing.assert_array_equal(restored[0], image)
    np.testing.assert_array_equal(restored[2], xy)
