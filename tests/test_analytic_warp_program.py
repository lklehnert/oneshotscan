"""Execution and differentiability of the composed analytic warp grammar."""

import pytest
import torch

from oneshotscan.geometry.analytic_warp_program import (
    AnalyticProgramNet,
    WarpProgramConfig,
    execute_program,
    initial_program,
)
from oneshotscan.geometry.function_transport import material_grid


@pytest.mark.parametrize("hinges,bumps", [(0, 0), (4, 0), (0, 9), (8, 16)])
def test_initialized_grammar_is_identity(hinges, bumps):
    config = WarpProgramConfig(hinges, bumps)
    program = initial_program(config, 2, dtype=torch.float64)
    points = material_grid((13, 11), dtype=torch.float64)
    actual = execute_program(program, config, points)
    torch.testing.assert_close(actual, points.expand(2, -1, -1, -1))


def test_projective_operator_matches_explicit_homogeneous_evaluation():
    config = WarpProgramConfig(0, 0)
    program = initial_program(config, 1, dtype=torch.float64)
    program[0, :6] = torch.tensor([0.7, 0.1, -0.05, -0.05, 0.6, 0.12])
    program[0, 6:] = torch.tensor([0.2, -0.3])
    points = material_grid((11, 9), dtype=torch.float64)
    denominator = 1 + 0.3 * (program[:, 6:].tanh()[:, :, None, None] * points).sum(
        1, keepdim=True
    )
    homogeneous = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
    expected = (
        torch.einsum("bij,bjhw->bihw", program[:, :6].reshape(1, 2, 3), homogeneous)
        / denominator
    )
    torch.testing.assert_close(execute_program(program, config, points), expected)


def test_hinge_and_bump_are_executed_as_compositions():
    config = WarpProgramConfig(1, 1)
    program = initial_program(config, 1, dtype=torch.float64)
    program[0, 11:13] = torch.tensor([0.6, -0.2])
    program[0, -2:] = torch.tensor([-0.5, 0.4])
    points = material_grid((17, 13), dtype=torch.float64)
    both = execute_program(program, config, points)
    hinge = execute_program(program[:, :14], WarpProgramConfig(1, 0), points)
    bump_program = torch.cat(
        (
            initial_program(WarpProgramConfig(0, 0), 1, dtype=torch.float64),
            program[:, 14:],
        ),
        dim=1,
    )
    composed = execute_program(bump_program, WarpProgramConfig(0, 1), hinge)
    torch.testing.assert_close(both, composed)
    assert (both - points).abs().max() > 0.01


def test_program_gradients_are_finite_and_displacements_receive_signal():
    config = WarpProgramConfig(2, 3)
    program = initial_program(config, 1, dtype=torch.float64).requires_grad_()
    points = material_grid((9, 7), dtype=torch.float64)
    actual = execute_program(program, config, points)
    loss = (actual - 0.7 * points - 0.1).square().mean()
    loss.backward()
    assert program.grad.isfinite().all()
    assert program.grad[:, 11:13].abs().sum() > 0
    assert program.grad[:, -2:].abs().sum() > 0


def test_rgb_model_predicts_grammar_parameters_without_a_free_grid_residual():
    config = WarpProgramConfig(2, 4)
    model = AnalyticProgramNet(config)
    prediction = model(torch.rand(2, 3, 64, 64), grid_hw=(13, 11))
    assert set(prediction) == {"program", "xy", "log_aspect"}
    assert prediction["program"].shape == (2, config.parameter_count)
    assert prediction["xy"].shape == (2, 2, 13, 11)
    prediction["xy"].square().mean().backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0


def test_parameter_count_mismatch_is_rejected():
    with pytest.raises(ValueError, match="parameter count"):
        execute_program(
            torch.zeros(1, 7), WarpProgramConfig(0, 0), material_grid((3, 3))
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_program_execution_and_gradients():
    config = WarpProgramConfig(2, 4)
    program = initial_program(config, 2, device="cuda").requires_grad_()
    actual = execute_program(program, config, material_grid((17, 13), device="cuda"))
    (actual - 0.8).square().mean().backward()
    assert program.grad.isfinite().all()
