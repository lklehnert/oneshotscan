"""Numerical controls for an independent, non-learned sheet model."""

import numpy as np
import pytest

from oneshotscan.geometry.ribbon_geometry import (
    RibbonCamera,
    StructuralTrace,
    fit_ribbon,
    polyline_residual,
)


def camera(*, angles=None, height=1.4):
    return RibbonCamera(
        np.array([0.12, -0.23, 0.07]),
        np.array([0.03, -0.04, 2.1]),
        1200.0,
        height,
        np.zeros(4) if angles is None else np.asarray(angles, dtype=float),
        (1000, 1200),
    )


def sides(model, points=49):
    along = np.linspace(0, 1, points)
    zeros = np.zeros(points)
    ones = np.ones(points)
    return [
        model.project(np.column_stack((along, zeros))),
        model.project(np.column_stack((ones, along))),
        model.project(np.column_stack((along, ones))),
        model.project(np.column_stack((zeros, along))),
    ]


@pytest.mark.parametrize("height", [0.45, 1.0, 2.6])
def test_each_strip_preserves_material_lengths(height):
    model = camera(angles=[0, 0.8, -0.4, 0.3], height=height)
    material = np.array([[0.02, 0.3], [0.22, 0.3], [0.02, 0.7]])
    points = model.surface(material)
    assert np.linalg.norm(points[1] - points[0]) == pytest.approx(0.2)
    assert np.linalg.norm(points[2] - points[0]) == pytest.approx(0.4 * height)
    first = points[1] - points[0]
    second = points[2] - points[0]
    assert first @ second == pytest.approx(0.0, abs=1e-12)


def test_material_arclength_survives_multiple_folds():
    model = camera(angles=[0, 0.7, -0.6, 0.2])
    material = np.column_stack((np.linspace(0, 1, 5), np.full(5, 0.3)))
    points = model.surface(material)
    length = np.linalg.norm(np.diff(points, axis=0), axis=-1).sum()
    assert length == pytest.approx(1.0)
    assert np.linalg.norm(points[-1] - points[0]) < 0.95


def test_projection_is_continuous_at_fold_hinges():
    model = camera(angles=[0, 0.9, -0.4, 0.5])
    hinge = np.array([[0.5 - 1e-8, 0.4], [0.5 + 1e-8, 0.4]])
    projected = model.project(hinge)
    assert np.linalg.norm(projected[1] - projected[0]) < 1e-4


def test_flat_front_parallel_projection():
    model = RibbonCamera(
        np.zeros(3), np.array([0, 0, 2]), 1000, 1.5, np.zeros(4), (1001, 1201)
    )
    actual = model.project(np.array([[0, 0], [0.5, 0.5], [1, 1]]))
    np.testing.assert_allclose(actual, [[350, 125], [600, 500], [850, 875]])


def test_projection_rejects_invisible_sheet():
    model = RibbonCamera(
        np.zeros(3), np.array([0, 0, -2]), 1000, 1.5, np.zeros(4), (1001, 1201)
    )

    with pytest.raises(ValueError, match="front of the camera"):
        model.grid((9, 7))


@pytest.mark.parametrize("uv", [[[0, np.nan]], [[-0.01, 0]], [[1, 1.01]]])
def test_material_coordinates_are_validated(uv):
    with pytest.raises(ValueError, match="Material coordinates"):
        camera().project(uv)


@pytest.mark.parametrize("shape", [(1, 5), (3, 0), (3.5, 4)])
def test_grid_shape_is_validated(shape):
    with pytest.raises(ValueError, match="two samples"):
        camera().grid(shape)


def test_polyline_distance_uses_segments_and_endpoints():
    curve = np.array([[0, 0], [2, 0], [2, 2]])
    points = np.array([[1, 1], [3, 1], [-1, 0], [2, 3]])
    residual = polyline_residual(points, curve)
    np.testing.assert_allclose(np.linalg.norm(residual, axis=-1), [1, 1, 1, 1])


def test_polyline_distance_handles_repeated_nodes():
    curve = np.array([[0, 0], [0, 0], [2, 0]])
    np.testing.assert_allclose(polyline_residual([[1, 1]], curve), [[0, 1]])


@pytest.mark.parametrize("score", [0, -1, 1.1, np.nan])
def test_trace_scores_are_validated(score):
    with pytest.raises(ValueError, match="Traces require"):
        StructuralTrace(np.zeros((3, 2)), score)


def test_flat_sheet_recovers_from_image_evidence():
    truth = camera()
    corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    fitted = fit_ribbon(
        truth.project(corner_uv),
        sides(truth),
        [],
        truth.image_hw,
        strips=4,
        focal_seeds=(1.0,),
        max_nfev=100,
    )
    assert fitted.diagnostics["boundary_p95_px"] < 0.1
    np.testing.assert_allclose(
        fitted.camera.grid((21, 15)), truth.grid((21, 15)), atol=1
    )
    assert fitted.diagnostics["uses_learned_weights"] is False


def test_folded_sheet_fits_curved_image_traces():
    truth = camera(angles=[0, 0.3, 0.6, 0.1])
    along = np.linspace(0.05, 0.95, 25)
    traces = [
        StructuralTrace(
            truth.project(np.column_stack((along, np.full_like(along, level)))),
            0.95,
        )
        for level in np.linspace(0.15, 0.85, 6)
    ]
    corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    fitted = fit_ribbon(
        truth.project(corner_uv),
        sides(truth),
        traces,
        truth.image_hw,
        strips=4,
        focal_seeds=(1.0,),
        max_nfev=180,
    )
    assert fitted.diagnostics["boundary_p95_px"] < 0.5
    assert max(fitted.diagnostics["initial_fit_trace_median_px"]) < 0.5
    delta = fitted.camera.grid((21, 15)) - truth.grid((21, 15))
    assert np.quantile(np.linalg.norm(delta, axis=-1), 0.95) < 2.0
