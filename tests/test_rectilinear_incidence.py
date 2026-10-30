import numpy as np
import pytest

from oneshotscan.geometry.rectilinear_incidence import (
    IncidenceTrace,
    chart_nodes,
    field_values_jacobian,
    interpolation_basis,
    invert_incidence,
    project_points,
    solve_incidence,
    tangent_page_corners,
    ordered_corner_indices,
    watershed_page,
)


def rectangle_boundary():
    t = np.linspace(0, 1, 33)
    return (
        np.column_stack((t, np.zeros_like(t))),
        np.column_stack((np.ones_like(t), t)),
        np.column_stack((t[::-1], np.ones_like(t))),
        np.column_stack((np.zeros_like(t), t[::-1])),
    )


def test_basis_partitions_unity_and_encodes_affine_fields():
    domain = np.array([[-0.04, -0.04], [1.04, 1.04]])
    points = np.array([[0, 0], [0.23, 0.71], [1, 1]])
    basis = interpolation_basis(points, domain, (11, 9))
    nodes = chart_nodes(domain, (11, 9)).reshape(-1, 2)
    np.testing.assert_allclose(basis.sum(-1), 1)
    np.testing.assert_allclose(basis @ nodes, points, atol=1e-12)


def test_forward_field_jacobians_and_inverse_are_exact_for_affine_chart():
    domain = np.array([[-0.1, -0.1], [1.1, 1.1]])
    field = chart_nodes(domain, (13, 11))
    points = np.array([[0.1, 0.2], [0.3, 0.7]])
    values, jacobians = field_values_jacobian(field, domain, points)
    np.testing.assert_allclose(values, points, atol=1e-12)
    np.testing.assert_allclose(jacobians, np.tile(np.eye(2), (2, 1, 1)), atol=1e-12)
    inverted, residual = invert_incidence(field, domain, output_hw=(17, 13))
    np.testing.assert_allclose(inverted, chart_nodes([[0, 0], [1, 1]], (17, 13)))
    assert residual < 1e-12


def test_boundary_only_control_preserves_full_rectangle():
    domain = np.array([[-0.04, -0.04], [1.04, 1.04]])
    field, diagnostics = solve_incidence(
        rectangle_boundary(), (), domain, grid_hw=(11, 9)
    )
    expected = chart_nodes(domain, (11, 9))
    np.testing.assert_allclose(field, expected, atol=1e-8)
    assert diagnostics["free_line_levels_by_axis"] == [[], []]


def test_internal_curve_level_is_free_and_can_be_straightened():
    domain = np.array([[-0.04, -0.04], [1.04, 1.04]])
    x = np.linspace(0.1, 0.9, 48)
    points = np.column_stack((x, 0.33 + 0.035 * np.sin(np.pi * x)))
    trace = IncidenceTrace(axis=1, points=points, cycle=0)
    field, diagnostics = solve_incidence(
        rectangle_boundary(), (trace,), domain, grid_hw=(17, 13)
    )
    values, _ = field_values_jacobian(field, domain, points)
    assert np.std(values[:, 1]) < np.std(points[:, 1]) * 0.5
    assert len(diagnostics["free_line_levels_by_axis"][1]) == 1


def test_horizon_and_missing_page_are_explicit_failures():
    with pytest.raises(ValueError):
        project_points(np.zeros((3, 3)), np.array([[0.1, 0.2]]))

    with pytest.raises(ValueError):
        watershed_page(np.full((120, 160, 3), 0.5, dtype=np.float32))


def test_edge_tangents_recover_corners_rounded_by_watershed():
    photo = np.full((120, 160, 3), 0.15, dtype=np.float32)
    photo[15:105, 20:140] = 0.9
    contour, _, _ = watershed_page(photo)
    indices = ordered_corner_indices(contour)
    corners = tangent_page_corners(contour, indices)
    expected = np.array([[20, 15], [139, 15], [139, 104], [20, 104]])
    np.testing.assert_allclose(corners, expected, atol=1e-8)
