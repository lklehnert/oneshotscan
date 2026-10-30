import numpy as np
import pytest

from oneshotscan.geometry.stroke_metric import StrokeRays
from oneshotscan.geometry.stroke_rectification import (
    axis_values,
    contrast_page_mesh,
    fit_stroke_chart,
    inverse_chart,
    inverse_separable_mesh,
    positive_axis,
    sample_chart,
)


def rectangle_mesh():
    v, u = np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 13), indexing="ij")
    return np.stack((20 + 200 * u, 10 + 150 * v), axis=-1)


def test_contrast_mesh_preserves_detected_four_sides():
    image = np.full((180, 240, 3), 0.15, dtype=np.float32)
    image[20:160, 20:220] = 0.9
    mesh, mask, ratio = contrast_page_mesh(image)
    expected = [[20, 20], [219, 20], [219, 159], [20, 159]]
    np.testing.assert_allclose(mesh[[0, 0, -1, -1], [0, -1, -1, 0]], expected)
    np.testing.assert_allclose(ratio, 199 / 139)
    assert mask.sum() == 140 * 200


def test_source_chart_inverse_and_jacobian_are_correct():
    mesh = rectangle_mesh()
    expected = np.array([[0.1, 0.2], [0.8, 0.6], [0.5, 0.4]])
    source, derivative = sample_chart(mesh, expected)
    recovered, inverse_derivative, supported = inverse_chart(mesh, source)
    np.testing.assert_allclose(recovered, expected, atol=1e-9)
    np.testing.assert_allclose(derivative, np.tile(np.diag([200, 150]), (3, 1, 1)))
    np.testing.assert_allclose(inverse_derivative, derivative)
    assert supported.all()


def test_outside_points_do_not_gain_chart_support_by_clipping():
    _, _, supported = inverse_chart(rectangle_mesh(), np.array([[5, 5], [300, 80]]))
    assert not supported.any()


def test_positive_axis_inverts_without_changing_the_rectangle_extent():
    knots = positive_axis(np.array([-1.5, 0.4, 1.2, -0.1]))
    assert (np.diff(knots) > 0).all()
    np.testing.assert_allclose(knots[[0, -1]], [0, 1])
    uniform = np.linspace(0, 1, len(knots))
    q = np.interp(np.linspace(0, 1, 101), knots, uniform)
    np.testing.assert_allclose(axis_values(q, knots)[0], np.linspace(0, 1, 101))
    grid = inverse_separable_mesh(rectangle_mesh(), knots, knots)
    np.testing.assert_allclose(
        grid[[0, 0, -1, -1], [0, -1, -1, 0]],
        [[20, 10], [220, 10], [220, 160], [20, 160]],
    )


def test_equal_width_rotated_strokes_recover_the_flat_chart_aspect():
    rng = np.random.default_rng(412)
    midpoint = rng.uniform([40, 30], [200, 140], (256, 2))
    angles = rng.uniform(0, 2 * np.pi, len(midpoint))
    delta = 5 * np.column_stack((np.cos(angles), np.sin(angles)))
    rays = StrokeRays(midpoint - delta / 2, midpoint + delta / 2, np.ones(256), {})
    horizontal, vertical, ratio, diagnostics = fit_stroke_chart(
        rectangle_mesh(), rays, initial_ratio=1.0
    )
    np.testing.assert_allclose(ratio, 4 / 3, rtol=0.03)
    np.testing.assert_allclose(horizontal, np.linspace(0, 1, 9), atol=0.02)
    np.testing.assert_allclose(vertical, np.linspace(0, 1, 9), atol=0.02)
    assert diagnostics["fitted_stroke_count"] == 256


def test_single_direction_strokes_are_explicitly_underconstrained():
    midpoint = np.column_stack((np.linspace(40, 200, 80), np.full(80, 70)))
    rays = StrokeRays(midpoint, midpoint + [5, 0], np.ones(80), {})
    with pytest.raises(ValueError, match="directions"):
        fit_stroke_chart(rectangle_mesh(), rays, 1.0)


def test_no_strokes_are_not_a_geometry_measurement():
    rays = StrokeRays(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), {})
    with pytest.raises(ValueError, match="64"):
        fit_stroke_chart(rectangle_mesh(), rays, 1.0)
