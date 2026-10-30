"""Oracle representation audits must retain coordinate frames and limitations."""

import numpy as np
import torch

from oneshotscan.evaluation.function_operator_audit import (
    held_out_residuals,
    normalized_native_xy,
    pixel_errors,
    projection_variants,
)
from oneshotscan.geometry.function_transport import material_grid, source_functions


def test_held_out_checks_are_zero_for_actual_pointwise_pullback():
    xy = material_grid((13, 11), dtype=torch.float64) * 0.7 + 0.08
    residual = held_out_residuals(source_functions(xy))
    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-12, rtol=0)


def test_phase_coordinate_compatibility_detects_independent_column_error():
    values = source_functions(material_grid((7, 5), dtype=torch.float64) * 0.5)
    values[:, 1] += 0.1
    assert held_out_residuals(values).abs().max() > 0.05


def test_native_targets_are_normalized_before_evaluating_source_functions():
    native_xy = np.array([[[0, 0], [1999, 0]], [[0, 999], [1999, 999]]], dtype=float)
    actual = normalized_native_xy(native_xy, (1000, 2000))
    torch.testing.assert_close(actual, material_grid((2, 2), dtype=torch.float64))


def test_exact_basis_has_no_projection_error():
    expected = material_grid((17, 13), dtype=torch.float64) * 0.7
    variants, checks = projection_variants(expected, (17, 13))

    for actual in variants.values():
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)

    assert checks["algebra"].abs().max() < 1e-12


def test_function_projection_interpolation_bias_is_visible():
    expected = material_grid((33, 25), dtype=torch.float64) * 0.7
    variants, checks = projection_variants(expected, (9, 7))
    torch.testing.assert_close(
        variants["coordinate_interpolation"], expected, atol=1e-12, rtol=0
    )
    assert (variants["all_function_projection"] - expected).abs().max() > 1e-6
    assert checks["held_out_compatibility"].max() > 1e-3


def test_native_error_respects_source_width_and_height_separately():
    expected = material_grid((5, 7), dtype=torch.float64)
    actual = expected.clone()
    actual[:, 0] += 2 / 1999
    actual[:, 1] += 4 / 999
    errors = pixel_errors(actual, expected, (1000, 2000))
    np.testing.assert_allclose(errors["source_px"], np.sqrt(5), atol=1e-12)
    np.testing.assert_allclose(
        errors["320eq_px"], np.hypot(320 / 2000, 2 * 320 / 1000), atol=1e-12
    )
