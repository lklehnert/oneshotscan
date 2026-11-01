"""Known synthetic physics controls for the experimental color-quadric method."""

import numpy as np
import pytest

from oneshotscan.geometry.chromatic_quadric import (
    color_height_field,
    fit_color_quadric,
    geodesic_chart,
    integrate_slopes,
    quadric_design,
)


def synthetic_patch_normals():
    y, x = np.meshgrid(
        np.linspace(-0.4, 0.4, 17), np.linspace(-0.4, 0.4, 19), indexing="ij"
    )
    normals = np.stack((-0.8 * x, -1.2 * y, np.ones_like(x)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    lights = np.array([[0.45, 0.08, 0.5], [-0.1, 0.4, 0.55], [0.1, -0.35, 0.5]])
    colors = normals.reshape(-1, 3) @ lights.T
    locations = np.stack((500 + 400 * x, 400 + 400 * y), axis=-1)
    return locations, normals, colors, lights


def test_unit_normal_quadric_recovers_controlled_uniform_material_constraint():
    _, normals, colors, lights = synthetic_patch_normals()
    directions, quadric, diagnostics = fit_color_quadric(colors, ridge=1e-10)
    inverse_lights = np.linalg.inv(lights)
    expected = inverse_lights.T @ inverse_lights
    np.testing.assert_allclose(quadric, expected, atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1, atol=1e-12)
    truth = normals.reshape(-1, 3)
    np.testing.assert_allclose(directions @ directions.T, truth @ truth.T, atol=1e-4)
    assert diagnostics["unit_constraint_rms_after_projection"] < 1e-5
    assert diagnostics["projected_eigenvalues"] == 0


def test_collinear_rgb_has_no_identifiable_quadric():
    gray = np.linspace(0.2, 0.8, 80)

    with pytest.raises(ValueError, match="rank deficient"):
        fit_color_quadric(np.column_stack((gray, gray, gray)))


def test_color_inputs_and_sample_count_are_validated():
    with pytest.raises(ValueError, match="Finite RGB"):
        quadric_design(np.full((30, 3), np.nan))

    with pytest.raises(ValueError, match="At least 24"):
        fit_color_quadric(np.ones((8, 3)))


def test_poisson_integration_recovers_constant_gradient_and_fixed_gauge():
    x = np.linspace(0, 0.7, 11)
    y = np.linspace(0, 1, 13)
    horizontal = np.full((13, 11), 0.15)
    vertical = np.full((13, 11), -0.23)
    depth, residual = integrate_slopes(horizontal, vertical, x, y)
    expected = 0.15 * x[None] - 0.23 * y[:, None]
    expected -= expected.ravel()[expected.size // 2]
    np.testing.assert_allclose(depth, expected, atol=1e-7)
    assert residual < 1e-7


def test_flat_geodesic_chart_keeps_complete_extent_and_infers_ratio():
    y, x = np.meshgrid(np.linspace(20, 120, 9), np.linspace(30, 230, 11), indexing="ij")
    source = np.stack((x, y), axis=-1)
    result, ratio, diagnostic = geodesic_chart(source, np.zeros((9, 11)))
    np.testing.assert_allclose(result, source, atol=1e-10)
    assert ratio == pytest.approx(2)
    assert diagnostic["graph_neighbors"] == 8


def test_height_increases_intrinsic_distances_without_changing_source_extent():
    y, x = np.meshgrid(np.linspace(0, 100, 9), np.linspace(0, 200, 11), indexing="ij")
    source = np.stack((x, y), axis=-1)
    result, ratio, _ = geodesic_chart(source, x * 0.5)
    np.testing.assert_allclose(result, source, atol=1e-10)
    assert ratio == pytest.approx(2 * np.sqrt(1.25))


def test_synthetic_color_pipeline_produces_active_finite_height_without_annotations():
    locations, _, colors, _ = synthetic_patch_normals()
    height, quadric, diagnostics = color_height_field(
        locations.reshape(-1, 2), colors, locations
    )
    assert np.isfinite(height).all() and np.isfinite(quadric).all()
    assert np.ptp(height) > 1
    assert diagnostics["image_formation"].startswith("uncontrolled-photo approximation")
    assert diagnostics["slope_limit_is_a_prior"] is True


def test_geodesic_chart_rejects_nonfinite_geometry():
    source = np.ones((3, 4, 2))

    with pytest.raises(ValueError, match="must be finite"):
        geodesic_chart(source, np.full((3, 4), np.nan))
