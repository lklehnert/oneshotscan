import numpy as np
import pytest

from oneshotscan.geometry.mapping_connection import (
    connection_operator,
    connection_targets,
    difference_operators,
    gauge_indices,
    reconstruct_connection,
)


def fixture_mapping(grid_hw=(13, 11)):
    v, u = np.meshgrid(
        np.linspace(0, 1, grid_hw[0]),
        np.linspace(0, 1, grid_hw[1]),
        indexing="ij",
    )
    return np.stack((0.1 + 0.7 * u + 0.08 * v**2, 0.2 + 0.6 * v + 0.03 * u * v), -1)


def test_derivative_stencils_are_exact_for_quadratic_functions_on_all_edges():
    mapping = fixture_mapping()
    du, dv, duu, duv, dvv = difference_operators(mapping.shape[:2])
    values = mapping.reshape(-1, 2)
    np.testing.assert_allclose((duu @ values)[:, 0], 0, atol=2e-13)
    np.testing.assert_allclose((duv @ values)[:, 1], 0.03, atol=2e-13)
    np.testing.assert_allclose((dvv @ values)[:, 0], 0.16, atol=2e-13)
    np.testing.assert_allclose((du @ values)[:, 0], 0.7, atol=2e-14)
    assert np.isfinite(dv @ values).all()


@pytest.mark.parametrize("reflected", [False, True])
def test_connection_reconstructs_a_chart_from_only_three_source_anchors(reflected):
    mapping = fixture_mapping()

    if reflected:
        mapping[..., 0] *= -1

    coefficients = connection_targets(mapping)
    indices = gauge_indices(mapping.shape[:2])
    anchors = mapping.reshape(-1, 2)[indices]
    result = reconstruct_connection(coefficients, anchors)
    np.testing.assert_allclose(result.mapping, mapping, atol=2e-9)
    assert result.anchor_error_max == 0
    assert result.residual_rms < 1e-11


def test_connection_is_invariant_under_affine_source_pose():
    mapping = fixture_mapping()
    affine = np.array([[1.3, 0.4], [-0.2, 0.7]])
    transformed = mapping @ affine.T + [10.0, -3.0]
    np.testing.assert_allclose(
        connection_targets(mapping), connection_targets(transformed), atol=1e-10
    )


def test_zero_connection_is_affine_without_a_dense_coordinate_anchor():
    mapping = fixture_mapping()
    mapping[..., 0] -= 0.08 * np.linspace(0, 1, 13)[:, None] ** 2
    mapping[..., 1] = 0.2 + 0.6 * np.linspace(0, 1, 13)[:, None]
    coefficients = connection_targets(mapping)
    np.testing.assert_allclose(coefficients, 0, atol=1e-12)
    anchors = mapping.reshape(-1, 2)[gauge_indices(mapping.shape[:2])]
    result = reconstruct_connection(np.zeros_like(coefficients), anchors)
    np.testing.assert_allclose(result.mapping, mapping, atol=2e-9)


def test_covariant_hessian_residual_is_zero_for_its_target_map():
    mapping = fixture_mapping()
    operator = connection_operator(connection_targets(mapping))
    np.testing.assert_allclose(operator @ mapping.reshape(-1, 2), 0, atol=1e-13)


def test_integration_is_affine_equivariant_for_inexact_predicted_connections():
    mapping = fixture_mapping()
    coefficients = connection_targets(mapping)
    coefficients += np.random.default_rng(19).normal(0, 0.05, coefficients.shape)
    anchors = mapping.reshape(-1, 2)[gauge_indices(mapping.shape[:2])]
    affine = np.array([[1.3, 0.4], [-0.2, 0.7]])
    original = reconstruct_connection(coefficients, anchors)
    transformed = reconstruct_connection(coefficients, anchors @ affine.T + [1, -2])
    np.testing.assert_allclose(
        transformed.mapping, original.mapping @ affine.T + [1, -2], atol=1e-9
    )


@pytest.mark.parametrize("shape", [(3, 7), (5, 1), (258, 6)])
def test_grid_limits_reject_invalid_inputs(shape):
    with pytest.raises(ValueError, match="bounded grid"):
        difference_operators(shape)


def test_degenerate_maps_and_anchors_are_not_hidden_by_a_prior():
    with pytest.raises(ValueError, match="Jacobians"):
        connection_targets(np.ones((7, 7, 2)))

    with pytest.raises(ValueError, match="noncollinear"):
        reconstruct_connection(np.zeros((7, 7, 3, 2)), np.ones((3, 2)))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_coefficients_are_rejected(bad):
    coefficients = np.zeros((7, 7, 3, 2))
    coefficients[2, 2, 1, 0] = bad

    with pytest.raises(ValueError, match="finite"):
        reconstruct_connection(coefficients, np.array([[0, 0], [1, 0], [0, 1]]))
