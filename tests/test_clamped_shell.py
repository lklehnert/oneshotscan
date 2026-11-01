import numpy as np
import pytest
import torch

from oneshotscan.geometry.clamped_shell import (
    ClampedShell,
    ShellSettings,
    shell_connectivity,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_flat_sheet_has_zero_elastic_energy_and_no_learned_parameters(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    shell = ClampedShell(1.4, ShellSettings(rows=7, cols=5), device=device)
    membrane, bending = shell.energy_terms(shell.rest)
    assert float(membrane) < 1e-28
    assert float(bending) < 1e-28
    assert list(shell.parameters()) == []


def test_energy_is_invariant_to_rigid_motion():
    shell = ClampedShell(1.4, ShellSettings(rows=7, cols=5))
    state = shell.rest.clone()
    state[:, 2] = 0.1 * torch.cos(state[:, 0] * 3) * torch.cos(state[:, 1] * 2)
    angle = 0.57
    rotation = state.new_tensor(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    changed = state @ rotation.T + state.new_tensor([0.7, -0.4, 1.3])
    torch.testing.assert_close(
        shell.energy(state), shell.energy(changed), rtol=1e-10, atol=1e-14
    )


def test_energy_gradient_matches_finite_differences():
    torch.manual_seed(7)
    shell = ClampedShell(1.3, ShellSettings(rows=5, cols=5, bending_ratio=1e-4))
    state = shell.rest.clone() + torch.randn_like(shell.rest) * 0.002
    state.requires_grad_(True)
    assert torch.autograd.gradcheck(shell.energy, (state,), fast_mode=True)


def test_relaxation_preserves_every_clamped_vertex_bit_exact():
    shell = ClampedShell(
        1.4,
        ShellSettings(rows=9, cols=7, bending_ratio=1e-3, iterations=150),
    )
    target = shell.rest.clone()
    target[:, 2] = 0.03 * torch.exp(-15 * target[:, :2].square().sum(dim=-1))
    relaxed, diagnostics = shell.relax(target.numpy())
    np.testing.assert_array_equal(relaxed[~shell.free], target.numpy()[~shell.free])
    assert diagnostics["clamped_boundary_bit_exact"] is True
    assert diagnostics["final_objective"] <= diagnostics["initial_objective"] + 1e-12
    assert (
        diagnostics["final_free_force_max_abs"]
        < diagnostics["initial_free_force_max_abs"]
    )
    assert diagnostics["global_error_lower_bound_established"] is False


def test_flat_equilibrium_remains_unchanged():
    shell = ClampedShell(1.5, ShellSettings(rows=7, cols=5))
    relaxed, diagnostics = shell.relax(shell.rest.numpy())
    np.testing.assert_array_equal(relaxed, shell.rest.numpy())
    assert diagnostics["stationarity_tolerance_met"] is True


def test_initial_uniform_force_fit_is_least_squares_projection():
    shell = ClampedShell(
        1.2,
        ShellSettings(rows=7, cols=7, body_mode="initial-force-fit"),
    )
    state = shell.rest.clone()
    state[:, 2] = 0.03 * torch.cos(state[:, 0] * 4)
    state.requires_grad_(True)
    gradient = torch.autograd.grad(shell.energy(state), state)[0][shell.free]
    body_force = shell.initial_body_force(state)
    residual = gradient - shell.mass[shell.free, None] * body_force
    assert residual.norm() <= gradient.norm() + 1e-12
    projected_residual = (shell.mass[shell.free, None] * residual).sum(dim=0)
    torch.testing.assert_close(
        projected_residual, torch.zeros_like(projected_residual), atol=1e-14, rtol=0
    )


def test_two_clamped_rings_hold_discrete_boundary_slopes():
    shell = ClampedShell(1.0, ShellSettings(rows=9, cols=7, clamped_rings=2))
    assert int(shell.free.sum()) == 5 * 3
    assert int((~shell.free).sum()) == 9 * 7 - 15


def test_sheet_connectivity_is_a_triangulated_disk():
    faces, hinges, hinge_edges = shell_connectivity(7, 5)
    vertices = 7 * 5
    boundary_edges = 2 * (7 - 1) + 2 * (5 - 1)
    edge_count = len(hinges) + boundary_edges
    assert vertices - edge_count + len(faces) == 1
    assert hinges.shape == (len(hinge_edges), 2)
    assert len(faces) == 2 * 6 * 4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": 4},
        {"cols": 4},
        {"rows": True},
        {"bending_ratio": -1},
        {"bending_ratio": np.nan},
        {"poisson_ratio": 0.5},
        {"body_mode": "unknown"},
        {"clamped_rings": 0},
        {"clamped_rings": 13},
        {"iterations": 0},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ShellSettings(**kwargs)


@pytest.mark.parametrize("height", [0, -1, np.nan, np.inf])
def test_material_height_must_be_positive(height):
    with pytest.raises(ValueError):
        ClampedShell(height)


def test_nonfinite_initial_state_is_rejected():
    shell = ClampedShell(1, ShellSettings(rows=5, cols=5))
    target = shell.rest.numpy().copy()
    target[6, 1] = np.nan

    with pytest.raises(ValueError):
        shell.relax(target)
