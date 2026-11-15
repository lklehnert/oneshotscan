"""Independent CPU coordinate conventions; no photograph/model quality claims."""

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid
from research.docgeonet_v4.predictor import (
    align_to_predicted_anchor,
    backward_map,
    prepare_rgb,
    rotate_parameter_grid,
)


def asymmetric_field(uv):
    u, v = uv[..., 0], uv[..., 1]
    return np.stack(
        (17 + 70 * u + 3 * v + 11 * u * v, 31 + 9 * u + 103 * v + 7 * u * v), axis=-1
    )


def analytic_pullback(uv, turns):
    u, v = uv[..., 0], uv[..., 1]
    pairs = ((u, v), (1 - v, u), (1 - u, 1 - v), (v, 1 - u))
    return np.stack(pairs[turns], axis=-1)


@pytest.mark.parametrize("turns", range(4))
def test_rectangular_parameter_rotation_has_common_uv_semantics_and_inverse(turns):
    original = asymmetric_field(uv_lattice((45, 31)))
    rotated = rotate_parameter_grid(original, turns)
    expected_hw = (31, 45) if turns % 2 else (45, 31)
    assert rotated.shape == (*expected_hw, 2)

    queries = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.13, 0.78], [0.61, 0.27]])
    expected = asymmetric_field(analytic_pullback(queries, turns))
    np.testing.assert_allclose(sample_grid(rotated, queries), expected, atol=1e-11)
    np.testing.assert_array_equal(rotate_parameter_grid(rotated, -turns), original)

    # All four domain rotations preserve orientation, unlike a reflection.
    epsilon = 1e-5
    center = np.array([[0.37, 0.42]])
    du = (
        sample_grid(rotated, center + [epsilon, 0])
        - sample_grid(rotated, center - [epsilon, 0])
    ) / (2 * epsilon)
    dv = (
        sample_grid(rotated, center + [0, epsilon])
        - sample_grid(rotated, center - [0, epsilon])
    ) / (2 * epsilon)
    assert float(du[0, 0] * dv[0, 1] - du[0, 1] * dv[0, 0]) > 0


@pytest.mark.parametrize("turns", range(4))
def test_registration_compares_normalized_fields_not_unequal_arrays(turns):
    original = asymmetric_field(uv_lattice((45, 31)))
    # Independent analytic anchor on a different, asymmetric knot lattice.
    anchor = asymmetric_field(analytic_pullback(uv_lattice((13, 19)), turns))
    aligned, diagnostic = align_to_predicted_anchor(original, anchor)
    np.testing.assert_array_equal(aligned, rotate_parameter_grid(original, turns))
    assert diagnostic["predicted_anchor_c4_turns_ccw"] == turns
    assert diagnostic["candidate_endpoint_grid_hws"] == [
        [45, 31],
        [31, 45],
        [45, 31],
        [31, 45],
    ]
    assert diagnostic["mean_distance_to_predicted_anchor_px"][turns] < 1e-11
    assert diagnostic["annotation_or_reference_used"] is False
    assert diagnostic["coordinate_blending"] is False


def test_upstream_preprocessing_256_and_no_input_change():
    photo = np.arange(19 * 37 * 3, dtype=np.uint16).reshape(19, 37, 3).astype(np.uint8)
    before = photo.copy()
    expected = cv2.resize(photo / 255.0, (256, 256), interpolation=cv2.INTER_LINEAR)
    actual = prepare_rgb(photo)
    np.testing.assert_array_equal(
        actual.numpy()[0], expected.transpose(2, 0, 1).astype(np.float32)
    )
    np.testing.assert_array_equal(photo, before)
    assert actual.dtype == torch.float32


def test_255_normalization_channel_order_and_source_endpoints():
    analysis = np.zeros((256, 256, 2), dtype=np.float32)
    analysis[..., 0] = 255
    actual = backward_map(analysis, (101, 301))
    expected = (
        (np.array([0.99, -0.99], dtype=np.float32).astype(float) + 1) * 0.5 * [300, 100]
    )
    np.testing.assert_allclose(
        actual, np.broadcast_to(expected, actual.shape), atol=1e-6
    )
    assert actual.shape == (45, 31, 2)


@pytest.mark.parametrize(
    "bad", [np.zeros((288, 288, 2)), np.full((256, 256, 2), np.nan)]
)
def test_invalid_analysis_rejected(bad):
    with pytest.raises(ValueError):
        backward_map(bad, (100, 200))


def test_asymmetric_native_resize_blur_and_endpoint_sampling_independently():
    y, x = np.mgrid[:256, :256].astype(np.float32)
    analysis = np.stack(
        (
            3 + 0.85 * x + 0.11 * y + 0.0003 * x * y,
            2 + 0.07 * x + 0.9 * y - 0.0002 * x * y,
        ),
        axis=-1,
    )
    actual = backward_map(analysis, (73, 157))

    native_channels = []
    for channel in range(2):
        normalized = (2 * (analysis[..., channel] / 255.0) - 1) * 0.99
        resized = cv2.resize(normalized, (157, 73), interpolation=cv2.INTER_LINEAR)
        native_channels.append(cv2.blur(resized, (3, 3)))

    native = np.stack(native_channels, axis=-1)
    xs = np.linspace(0, 156, 31)
    ys = np.linspace(0, 72, 45)
    expected = np.empty((45, 31, 2))
    for row, y_value in enumerate(ys):
        y0 = int(np.floor(y_value))
        y1 = min(y0 + 1, 72)
        fy = y_value - y0
        for column, x_value in enumerate(xs):
            x0 = int(np.floor(x_value))
            x1 = min(x0 + 1, 156)
            fx = x_value - x0
            value = (1 - fy) * (
                (1 - fx) * native[y0, x0] + fx * native[y0, x1]
            ) + fy * ((1 - fx) * native[y1, x0] + fx * native[y1, x1])
            expected[row, column] = (value.astype(float) + 1) * 0.5 * [156, 72]

    np.testing.assert_allclose(actual, expected, atol=1e-5)
    np.testing.assert_allclose(
        actual[0, 0], (native[0, 0].astype(float) + 1) * 0.5 * [156, 72]
    )
    np.testing.assert_allclose(
        actual[-1, -1], (native[-1, -1].astype(float) + 1) * 0.5 * [156, 72]
    )


@pytest.mark.parametrize("kind", ["missing", "mixed-prefix", "nonfinite", "hash"])
def test_complete_safe_loader_never_merges_or_accepts_bad_states(tmp_path, kind):
    from research.docgeonet_v4.checkpoint import load_strict, sha256

    model = torch.nn.Linear(3, 2)
    state = {
        "module." + key: value.clone() for key, value in model.state_dict().items()
    }
    if kind == "missing":
        del state["module.bias"]
    elif kind == "mixed-prefix":
        state["other.bias"] = state.pop("module.bias")
    elif kind == "nonfinite":
        state["module.weight"][0, 0] = float("nan")

    path = tmp_path / "state.pt"
    torch.save(state, path)
    digest = "0" * 64 if kind == "hash" else sha256(path)
    with pytest.raises((ValueError, RuntimeError)):
        load_strict(model, path, digest, "module.")


def test_predicted_mask_geometry_is_not_photo_support_and_overlay_is_separate(tmp_path):
    from scripts.compare_raw_v4_docgeonet import localization, overlay

    # Inset synthetic nodes avoid last-bit endpoint overshoot under the
    # deliberately unchanged strict photo-bounds diagnostic policy.
    grid = uv_lattice((5, 3)) * [97, 77] + [1, 1]
    probability = np.ones((256, 256), dtype=np.float32)
    result = localization(grid, "endpoints", probability, (80, 100), (1200, 1200))
    assert result["predicted_mask_not_ground_truth"] is True
    assert result["interior"]["photo_support_fraction"] == 1
    assert result["interior"]["predicted_foreground_fraction"] == 1

    background = localization(
        grid, "endpoints", 1 - probability, (80, 100), (1200, 1200)
    )
    assert background["interior"]["photo_support_fraction"] == 1
    assert background["interior"]["predicted_foreground_fraction"] == 0

    photo = np.zeros((80, 100, 3), dtype=np.float32)
    before = photo.copy()
    path = tmp_path / "diagnostic.png"
    overlay(path, photo, grid, probability)
    assert path.exists()
    np.testing.assert_array_equal(photo, before)
