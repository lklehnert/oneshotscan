import numpy as np
import pytest
import torch

from oneshotscan.evaluation.state_space_training import (
    balanced_groups,
    canonical,
    geometry_loss,
    training_target,
)


def test_training_target_retains_full_page_and_material_ratio():
    y, x = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    xy = np.stack((x * 400 + 100, y * 500 + 50), axis=-1)
    xyz = np.stack((x * 2, y * 3, x * 0), axis=-1)
    grid, aspect = training_target(np.zeros((640, 640, 3)), xy, xyz, (17, 13))
    np.testing.assert_allclose(grid[:, 0, 0], 2 * (xy[0, 0] + 0.5) / 640 - 1, atol=1e-7)
    np.testing.assert_allclose(
        grid[:, -1, -1], 2 * (xy[-1, -1] + 0.5) / 640 - 1, atol=1e-7
    )
    assert np.exp(aspect) == pytest.approx(2 / 3)


def test_target_rotation_changes_material_axes_consistently():
    y, x = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    xy = np.stack((y * 400 + 100, 550 - x * 500), axis=-1)
    xyz = np.stack((x * 2, y * 3, x * 0), axis=-1)
    grid, aspect = training_target(np.zeros((640, 640, 3)), xy, xyz, (17, 13))
    assert np.exp(aspect) == pytest.approx(3 / 2)
    assert grid[0, 0, 0] < grid[0, 0, -1]
    assert grid[1, 0, 0] < grid[1, -1, 0]


def test_full_node_tail_edges_and_differences_have_gradients():
    grid = torch.zeros(2, 2, 89, 61, requires_grad=True)
    aspect = torch.zeros(2, requires_grad=True)
    target = torch.full_like(grid, 0.01)
    loss, terms, distances = geometry_loss(
        {"grid": grid, "log_aspect": aspect}, target, torch.ones(2) * 0.1
    )
    loss.backward()
    assert set(terms) == {"node", "tail", "edge", "differential", "aspect"}
    assert distances.shape == (2, 89, 61)
    assert (grid.grad.abs().sum(dim=1) > 0).all()
    assert (aspect.grad.abs() > 0).all()


def test_zero_geometry_error_has_finite_zero_gradients():
    grid = torch.zeros(2, 2, 17, 13, requires_grad=True)
    aspect = torch.zeros(2, requires_grad=True)
    loss, _, _ = geometry_loss(
        {"grid": grid, "log_aspect": aspect}, grid.detach(), aspect.detach()
    )
    loss.backward()
    assert loss == 0
    assert torch.isfinite(grid.grad).all()


def test_balancing_keeps_only_the_two_permitted_sources():
    groups = balanced_groups(
        [
            {"source_dataset": "doc3d"},
            {"source_dataset": "uvdoc-raw"},
            {"source_dataset": "doc3d"},
        ]
    )
    assert groups == [[0, 2], [1]]

    with pytest.raises(ValueError):
        balanced_groups([{"source_dataset": "external"}])


def test_resume_identity_handles_json_tuple_roundtrip():
    assert canonical({"shape": (89, 61)}) == canonical({"shape": [89, 61]})
