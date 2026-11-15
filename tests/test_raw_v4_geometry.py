"""Synthetic checks, independent of the real development photos and labels."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import render_raw
from research.raw_v4_geometry.predictor import (
    ANALYSIS_HW,
    CONTEXT,
    GeometryControls,
    analyze_oriented,
    correction_guard,
    extrapolate_grid,
    nonlinear_correction,
    oriented_frame,
)


def anchor_grid(shape=(45, 31)):
    return uv_lattice(shape) * [180, 230] + [40, 50]


@pytest.mark.parametrize("angle", [0, 15, 44, 89, 90, 135])
def test_oriented_transform_is_positive_reversible_affine(angle):
    mask = np.zeros((320, 300), np.uint8)
    corners = cv2.boxPoints(((150, 160), (110, 190), angle))
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    matrix, diagnostics = oriented_frame(mask)
    assert np.linalg.det(matrix[:, :2]) > 0
    assert abs(matrix[:, 0] @ matrix[:, 1]) < 1e-12
    assert 0 <= diagnostics["axis_departure_degrees"] <= 45

    points = np.array([[0, 0], [487, 711], [111.7, 439.2]])
    source = points @ matrix[:, :2].T + matrix[:, 2]
    inverse = cv2.invertAffineTransform(matrix)
    replay = source @ inverse[:, :2].T + inverse[:, 2]
    np.testing.assert_allclose(replay, points, atol=1e-10)


@pytest.mark.parametrize("shape", [(3,), (1, 20)])
def test_invalid_mask_shapes_rejected(shape):
    with pytest.raises(ValueError):
        oriented_frame(np.ones(shape))


def test_empty_and_tiny_foregrounds_rejected():
    mask = np.zeros((320, 300), np.uint8)
    with pytest.raises(ValueError, match="Empty"):
        oriented_frame(mask)

    mask[30:40, 30:40] = 1
    with pytest.raises(ValueError, match="small"):
        oriented_frame(mask)


def test_analysis_warp_uses_inverse_pixel_center_transform():
    height, width = ANALYSIS_HW
    y, x = np.mgrid[:height, :width]
    photo = np.stack([x / (width - 1), y / (height - 1), np.ones_like(x)], -1)
    matrix = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    np.testing.assert_allclose(analyze_oriented(photo, matrix), photo, atol=5e-8)


def test_context_extrapolation_is_exact_for_affine_grid():
    uv = np.array([[-0.05, -0.05], [1.05, 1.05], [0.123, 0.789]])
    np.testing.assert_allclose(
        extrapolate_grid(anchor_grid(), uv), uv * [180, 230] + [40, 50], atol=1e-11
    )


def test_second_global_affine_prediction_has_no_nonlinear_correction():
    uv = uv_lattice((45, 31))
    predicted = uv @ np.array([[450, 12], [-3, 640]]) + [12, 18]
    _, correction = nonlinear_correction(predicted, (45, 31))
    np.testing.assert_allclose(correction, 0, atol=2e-15)


def test_nonlinear_correction_is_nonzero_and_boundary_taper_exact():
    uv = uv_lattice((45, 31))
    predicted = uv * [487, 711]
    predicted[..., 1] += 7 * np.sin(2 * np.pi * uv[..., 0])
    _, correction = nonlinear_correction(predicted, (45, 31))
    assert np.max(np.abs(correction)) > 0.001
    np.testing.assert_array_equal(correction[[0, -1]], 0)
    np.testing.assert_array_equal(correction[:, [0, -1]], 0)


@pytest.mark.parametrize("problem", ["trust", "domain", "fold", "nan"])
def test_guard_rejects_unsafe_proposals(problem):
    anchor = anchor_grid()
    uv = uv_lattice(anchor.shape[:2])
    query, proposal = uv.copy(), anchor.copy()
    if problem == "trust":
        query[20, 15, 0] += 0.03
    elif problem == "domain":
        query[0, 0, 0] = -0.001
    elif problem == "fold":
        proposal = proposal[:, ::-1].copy()
    else:
        query[20, 15] = np.nan

    assert correction_guard(anchor, proposal, query, (320, 300)) is not None


def test_guard_accepts_identity_and_rejects_near_collapse():
    anchor = anchor_grid()
    query = uv_lattice(anchor.shape[:2])
    assert correction_guard(anchor, anchor, query, (320, 300)) is None
    proposal = anchor.copy()
    proposal[20, 15, 0] = proposal[20, 14, 0] + 0.01
    assert correction_guard(anchor, proposal, query, (320, 300)) is not None


def test_iteration_composes_coordinates_and_preserves_exact_boundary():
    anchor = anchor_grid()
    uv = uv_lattice(anchor.shape[:2])
    prediction = (uv + CONTEXT) / (1 + 2 * CONTEXT) * [487, 711]
    prediction[..., 1] += 4 * np.sin(2 * np.pi * uv[..., 0])
    controls = GeometryControls.__new__(GeometryControls)
    controls.analysis_predictor = SimpleNamespace(
        predict_frame=lambda image: {"xy": prediction}
    )
    photo = np.random.default_rng(5).random((320, 300, 3), dtype=np.float32)
    result = controls.iterate(photo, anchor)
    assert result["geometry_diagnostics"]["used"]
    assert np.max(np.abs(result["xy"] - anchor)) > 0.05
    np.testing.assert_array_equal(result["xy"][[0, -1]], anchor[[0, -1]])
    np.testing.assert_array_equal(result["xy"][:, [0, -1]], anchor[:, [0, -1]])

    # Output remains precisely a sampler of the original, not the analysis.
    first, valid = render_raw(photo, result["xy"], (101, 83))
    second, replay_valid = render_raw(photo, result["proposal"], (101, 83))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(valid, replay_valid)


def test_rejected_iteration_returns_bit_exact_anchor():
    anchor = anchor_grid()
    uv = uv_lattice(anchor.shape[:2])
    prediction = (uv + CONTEXT) / (1 + 2 * CONTEXT) * [487, 711]
    prediction[..., 1] += 100 * np.sin(2 * np.pi * uv[..., 0])
    controls = GeometryControls.__new__(GeometryControls)
    controls.analysis_predictor = SimpleNamespace(
        predict_frame=lambda image: {"xy": prediction}
    )
    result = controls.iterate(np.ones((320, 300, 3), np.float32), anchor)
    assert not result["geometry_diagnostics"]["used"]
    np.testing.assert_array_equal(result["xy"], anchor)


def test_pose_gate_and_failed_outline_retain_exact_anchor():
    anchor = anchor_grid()
    controls = GeometryControls.__new__(GeometryControls)
    controls.framed = SimpleNamespace(predict_frame=lambda photo: {"xy": anchor})
    controls.oriented = lambda photo, base: {
        "xy": anchor + 0.1,
        "geometry_diagnostics": {"used": True, "axis_departure_degrees": 2},
    }
    controls.iterate = lambda photo, base: {"xy": base}
    result = controls.predict_variants(np.ones((320, 300, 3)))
    np.testing.assert_array_equal(result["rotation-gated"]["xy"], anchor)

    def fail(photo, base):
        raise ValueError("bad outline")

    controls.oriented = fail
    result = controls.predict_variants(np.ones((320, 300, 3)))
    np.testing.assert_array_equal(result["oriented-balanced"]["xy"], anchor)
