"""Relative affine constraints, coordinate units and complete-domain inversion."""

import numpy as np
import pytest

from oneshotscan.geometry.affine_chart import (
    AffineChart,
    AffineRelation,
    chart_nodes,
    chart_operators,
    invert_affine_chart,
    relation_operator,
    sample_chart,
    solve_affine_chart,
)


def rectangle_boundary(corners, count=25):
    points = []
    axes = []
    values = []
    edge_axes = (1, 0, 1, 0)
    edge_values = (0, 1, 1, 0)

    for edge in range(4):
        t = np.linspace(0, 1, count) ** 1.7
        first = corners[edge]
        second = corners[(edge + 1) % 4]
        points.extend((1 - t[:, None]) * first + t[:, None] * second)
        axes.extend([edge_axes[edge]] * count)
        values.extend([edge_values[edge]] * count)

    return np.asarray(points), np.asarray(axes), np.asarray(values)


def test_bilinear_values_and_unit_domain_derivatives_are_exact_for_affine_field():
    domain = np.array([[30.0, -15.0], [830.0, 185.0]])
    nodes = chart_nodes(domain, (13, 9))
    unit = (nodes - domain[0]) / (domain[1] - domain[0])
    matrix = np.array([[0.8, 0.17], [-0.09, 1.2]])
    offset = np.array([0.03, 0.1])
    field = unit @ matrix.T + offset
    queries = np.array([[30, -15], [830, 185], [230, 85], [472, 113]])
    predicted, jacobians = sample_chart(field, queries, domain)
    expected = ((queries - domain[0]) / (domain[1] - domain[0])) @ matrix.T
    np.testing.assert_allclose(predicted, expected + offset, atol=1e-12)
    np.testing.assert_allclose(jacobians, np.tile(matrix, (len(queries), 1, 1)))


@pytest.mark.parametrize("axis", [0, 1])
def test_derivatives_match_finite_differences_in_anisotropic_source_frame(axis):
    rng = np.random.default_rng(84)
    domain = np.array([[10, 20], [710, 180]], dtype=float)
    field = rng.normal(size=(11, 7, 2))
    points = np.array([[113, 77], [519, 133]], dtype=float)
    displacement = np.zeros(2)
    displacement[axis] = 1e-7 * (domain[1, axis] - domain[0, axis])
    lower, _ = sample_chart(field, points - displacement, domain)
    upper, jacobians = sample_chart(field, points + displacement, domain)
    np.testing.assert_allclose(
        (upper - lower) / 2e-7, jacobians[..., axis], rtol=1e-6, atol=1e-6
    )


def test_relative_affine_constraint_uses_correct_order_and_native_pixel_scaling():
    domain = np.array([[100, 50], [900, 250]], dtype=float)
    unit = chart_nodes([[0, 0], [1, 1]], (9, 7))
    field = unit.copy()
    field[..., 0] += 0.08 * np.sin(np.pi * unit[..., 0]) * np.sin(np.pi * unit[..., 1])
    first = np.array([[230, 110]], dtype=float)
    second = np.array([[710, 190]], dtype=float)
    _, first_jacobian = sample_chart(field, first, domain)
    _, second_jacobian = sample_chart(field, second, domain)
    relative_unit = np.linalg.solve(second_jacobian[0], first_jacobian[0])
    span = domain[1] - domain[0]
    relative_pixels = relative_unit * span[:, None] / span[None, :]
    relation = AffineRelation(first[0], second[0], relative_pixels)
    operator, confidence = relation_operator([relation], domain, field.shape[:2])
    np.testing.assert_allclose(operator @ field.reshape(-1, 2), 0, atol=1e-12)
    np.testing.assert_array_equal(confidence, [1, 1])
    wrong = AffineRelation(first[0], second[0], np.linalg.inv(relative_pixels))
    wrong_operator, _ = relation_operator([wrong], domain, field.shape[:2])
    assert np.linalg.norm(wrong_operator @ field.reshape(-1, 2)) > 0.01


@pytest.mark.parametrize("reflected", [False, True])
def test_complete_rectangle_inversion_preserves_orientation_and_source_extent(
    reflected,
):
    corners = np.array([[20, 30], [620, 30], [620, 430], [20, 430]], dtype=float)

    if reflected:
        corners = corners[[1, 0, 3, 2]]

    points, axes, values = rectangle_boundary(corners)
    chart = solve_affine_chart(corners, points, axes, values, grid_hw=(9, 7))
    backward, diagnostics = invert_affine_chart(chart, output_hw=(31, 23))
    unit = chart_nodes([[0, 0], [1, 1]], (31, 23))
    expected = np.stack((20 + 600 * unit[..., 0], 30 + 400 * unit[..., 1]), -1)

    if reflected:
        expected[..., 0] = 640 - expected[..., 0]

    np.testing.assert_allclose(backward, expected, atol=1e-5)
    assert chart.diagnostics["orientation"] == (-1 if reflected else 1)
    assert chart.diagnostics["relative_affine_observations"] == 0
    assert diagnostics["inverse_material_residual_max"] < 1e-7


def test_consistent_relations_recover_interior_deformation_missing_from_boundaries():
    corners = np.array([[0, 0], [800, 0], [800, 300], [0, 300]], dtype=float)
    boundary, axes, values = rectangle_boundary(corners)
    domain = np.array([[-32, -12], [832, 312]], dtype=float)
    nodes = chart_nodes(domain, (13, 11))
    unit = nodes / np.array([800, 300])
    target = unit.copy()
    target[..., 0] += 0.07 * np.sin(np.pi * unit[..., 0]) * np.sin(np.pi * unit[..., 1])
    rng = np.random.default_rng(419)
    first = rng.uniform([70, 30], [730, 270], size=(200, 2))
    second = rng.uniform([70, 30], [730, 270], size=(200, 2))
    _, first_jacobians = sample_chart(target, first, domain)
    _, second_jacobians = sample_chart(target, second, domain)
    relative = np.linalg.solve(second_jacobians, first_jacobians)
    span = domain[1] - domain[0]
    relative *= span[None, :, None] / span[None, None, :]
    relations = [
        AffineRelation(a, b, affine) for a, b, affine in zip(first, second, relative)
    ]
    baseline = solve_affine_chart(
        corners, boundary, axes, values, domain=domain, grid_hw=(13, 11)
    )
    reconstructed = solve_affine_chart(
        corners,
        boundary,
        axes,
        values,
        relations,
        domain=domain,
        grid_hw=(13, 11),
    )
    queries = chart_nodes([[60, 20], [740, 280]], (29, 23)).reshape(-1, 2)
    expected, _ = sample_chart(target, queries, domain)
    initial, _ = sample_chart(baseline.field, queries, domain)
    fitted, jacobians = sample_chart(reconstructed.field, queries, domain)
    initial_error = np.linalg.norm(initial - expected, axis=1)
    fitted_error = np.linalg.norm(fitted - expected, axis=1)
    assert np.median(fitted_error) < 0.4 * np.median(initial_error)
    assert (np.linalg.det(jacobians) > 0).all()
    assert reconstructed.diagnostics["relative_affine_observations"] == 200
    assert (
        reconstructed.diagnostics["relation_residual_median_after"]
        < reconstructed.diagnostics["relation_residual_median_before"]
    )


@pytest.mark.parametrize(
    "affine, confidence",
    [(np.eye(2), 0), (np.eye(2), 2), (np.diag([-1, 1]), 1), (np.zeros((2, 2)), 1)],
)
def test_unsupported_or_orientation_reversing_local_matches_are_rejected(
    affine, confidence
):
    relation = AffineRelation(
        np.array([0.2, 0.3]), np.array([0.7, 0.8]), affine, confidence
    )

    with pytest.raises(ValueError, match="positive finite support"):
        relation_operator([relation], np.array([[0, 0], [1, 1]]), (7, 5))


def test_empty_relation_operator_keeps_the_explicit_no_relation_control():
    operator, confidence = relation_operator([], [[0, 0], [1, 1]], (9, 7))
    assert operator.shape == (0, 63)
    assert confidence.shape == (0,)


@pytest.mark.parametrize("points", [[[1.1, 0.5]], [[np.nan, 0.2]], [[0.2, 0.3, 0.4]]])
def test_invalid_chart_queries_fail_instead_of_being_clipped_or_hidden(points):
    with pytest.raises(ValueError):
        chart_operators(points, [[0, 0], [1, 1]], (7, 5))


def test_missing_boundary_axis_is_rejected_before_solving():
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    points, axes, values = rectangle_boundary(corners)

    with pytest.raises(ValueError, match="observations"):
        solve_affine_chart(corners, points, np.zeros_like(axes), values)


def test_singular_chart_cannot_return_a_fake_complete_inverse():
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    chart = AffineChart(
        np.full((7, 5, 2), 0.5), np.array([[0, 0], [1, 1]]), corners, {}
    )

    with pytest.raises(ValueError, match="singular"):
        invert_affine_chart(chart, output_hw=(11, 9))
