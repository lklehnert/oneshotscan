"""Numerical controls for source-image domain uniformization."""

import numpy as np
import pytest

from oneshotscan.geometry.domain_uniformization import (
    backward_domain_grid,
    grid_triangles,
    solve_domain_chart,
)


def rectangle_grid(height=17, width=13, *, extent=(3.0, 5.0)):
    v, u = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    return np.stack((u * extent[0], v * extent[1]), axis=-1)


@pytest.mark.parametrize("extent", [(3.0, 5.0), (7.0, 2.0), (1.0, 1.0)])
def test_rectangle_has_exact_coordinates_modulus_and_reciprocity(extent):
    source = rectangle_grid(extent=extent)
    chart = solve_domain_chart(source)
    expected = rectangle_grid(extent=(1.0, 1.0)).reshape(-1, 2)
    np.testing.assert_allclose(chart.uv, expected, atol=2e-12)
    assert chart.width_over_height == pytest.approx(extent[0] / extent[1], rel=2e-12)
    assert chart.diagnostics["energy_reciprocity_residual"] < 1e-11
    assert chart.diagnostics["conformal_residual_p95"] < 1e-11
    assert chart.diagnostics["linear_relative_residual"] < 1e-11
    assert chart.diagnostics["geometry_was_clamped"] is False
    recovered = backward_domain_grid(chart, (23, 19))
    np.testing.assert_allclose(
        recovered, rectangle_grid(23, 19, extent=extent), atol=2e-11
    )


def test_similarity_of_source_domain_does_not_change_the_modulus():
    source = rectangle_grid(extent=(4.0, 3.0))
    angle = 0.47
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    transformed = source @ rotation.T * 214.0 + [790.0, 320.0]
    chart = solve_domain_chart(transformed)
    assert chart.width_over_height == pytest.approx(4 / 3, rel=1e-10)
    recovered = backward_domain_grid(chart)
    expected = rectangle_grid(89, 61, extent=(4.0, 3.0)) @ rotation.T * 214.0
    np.testing.assert_allclose(recovered, expected + [790.0, 320.0], atol=2e-8)


def test_known_conformal_deformation_converges_under_mesh_refinement():
    errors = []

    for edge in (17, 33):
        source = rectangle_grid(edge, edge, extent=(1.0, 1.0))
        complex_points = source[..., 0] + 1j * source[..., 1]
        deformed = complex_points + 0.12 * complex_points**2
        grid = np.stack((deformed.real, deformed.imag), axis=-1)
        chart = solve_domain_chart(grid)
        expected = source.reshape(-1, 2)
        errors.append(float(np.linalg.norm(chart.uv - expected, axis=-1).max()))
        assert chart.width_over_height == pytest.approx(1.0, abs=0.01)

    assert errors[1] < errors[0] * 0.7
    assert errors[1] < 0.002


def test_unchanged_boundary_cannot_identify_internal_paper_deformation():
    material = rectangle_grid(25, 25, extent=(1.0, 1.0))
    source = material.copy()
    source[..., 0] += (
        0.08 * np.sin(np.pi * material[..., 0]) * np.sin(np.pi * material[..., 1])
    )
    chart = solve_domain_chart(source)
    prediction = backward_domain_grid(chart, (25, 25))
    np.testing.assert_allclose(prediction, material, atol=2e-11)
    assert np.linalg.norm(prediction - source, axis=-1).max() > 0.079


@pytest.mark.parametrize("grid_hw", [(2, 5), (5, 514), (True, 5), (5,), None])
def test_invalid_mesh_dimensions_are_rejected(grid_hw):
    with pytest.raises(ValueError, match="dimensions"):
        grid_triangles(grid_hw)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_mesh_is_rejected(value):
    source = rectangle_grid()
    source[3, 4, 0] = value

    with pytest.raises(ValueError, match="finite"):
        solve_domain_chart(source)


def test_folded_or_collapsed_source_mesh_is_rejected():
    for source in (rectangle_grid()[::-1], np.zeros((5, 5, 2))):
        with pytest.raises(ValueError):
            solve_domain_chart(source)


@pytest.mark.parametrize("output_hw", [(1, 5), (5, 514), (False, 5), (5,), None])
def test_inverse_rejects_invalid_output_dimensions(output_hw):
    chart = solve_domain_chart(rectangle_grid())

    with pytest.raises(ValueError, match="dimensions"):
        backward_domain_grid(chart, output_hw)
