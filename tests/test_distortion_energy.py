"""Numerical and learning-signal controls for candidate unwarping scores."""

import pytest
import torch

from oneshotscan.geometry.distortion_energy import (
    PatchDistortionEnergy,
    patch_material_grid,
    random_patch_distortions,
    ranking_loss,
    sampled_patches,
)
from oneshotscan.geometry.flow_matching import normalized_source_xy


def identity_mapping(height, width, *, device="cpu"):
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return normalized_source_xy(torch.stack((x, y), dim=-1), (height, width)).permute(
        2, 0, 1
    )[None]


def test_patch_grid_keeps_center_and_complete_local_span():
    centers = torch.tensor([[[0.5, 0.6]]])
    affine = torch.eye(2)[None, None]
    grid = patch_material_grid(centers, affine, side=17, span=0.4)
    torch.testing.assert_close(grid[0, 0, 8, 8], centers[0, 0])
    torch.testing.assert_close(grid[0, 0, 0, 0], torch.tensor([0.3, 0.4]))
    torch.testing.assert_close(grid[0, 0, -1, -1], torch.tensor([0.7, 0.8]))


def test_source_sampling_preserves_pixel_center_conventions():
    height, width = 65, 49
    y, x = torch.meshgrid(
        torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij"
    )
    photo = torch.stack((x, y, torch.full_like(x, 0.4)))[None]
    mapping = identity_mapping(height, width)
    material = patch_material_grid(
        torch.tensor([[[0.5, 0.5]]]), torch.eye(2)[None, None], side=17, span=0.4
    )
    patches, supported = sampled_patches(photo, mapping, material)
    torch.testing.assert_close(
        patches[0, 0, :2].permute(1, 2, 0), material[0, 0], atol=1e-6, rtol=1e-6
    )
    assert supported.all()
    torch.testing.assert_close(patches[0, 0, 2], torch.full((17, 17), 0.4))


def test_candidate_distortion_does_not_hide_outside_material_samples():
    photo = torch.rand(1, 3, 64, 64)
    material = patch_material_grid(
        torch.tensor([[[0.03, 0.03]]]), torch.eye(2)[None, None], side=17, span=0.4
    )
    _, supported = sampled_patches(photo, identity_mapping(64, 64), material)
    assert 0 < supported.float().mean() < 1


def test_random_affines_preserve_area_and_change_shape():
    generator = torch.Generator().manual_seed(1297)
    affine, quadratic, magnitude = random_patch_distortions(
        3, 5, device="cpu", dtype=torch.float32, generator=generator
    )
    torch.testing.assert_close(
        torch.linalg.det(affine), torch.ones(3, 5), atol=5e-7, rtol=1e-6
    )
    assert quadratic.shape == (3, 5, 2, 3)
    assert magnitude.min() > 0
    assert torch.linalg.eigvalsh(affine).min() > 0


def test_matched_ranking_has_the_expected_gradient_direction():
    positive = torch.zeros(3, requires_grad=True)
    negative = torch.zeros(3, requires_grad=True)
    magnitude = torch.full((3,), 0.3)
    loss, metrics = ranking_loss(positive, negative, magnitude)
    loss.backward()
    assert (positive.grad > 0).all()
    assert (negative.grad < 0).all()
    good, _ = ranking_loss(torch.zeros(3), torch.ones(3), magnitude)
    assert good < loss
    assert metrics["pair_accuracy"] == 0


def test_unsupported_pairs_do_not_contribute_to_ranking():
    positive = torch.tensor([0.0, 100.0], requires_grad=True)
    negative = torch.tensor([1.0, -100.0], requires_grad=True)
    loss, _ = ranking_loss(
        positive, negative, torch.ones(2), torch.tensor([True, False])
    )
    loss.backward()
    assert positive.grad[1] == 0
    assert negative.grad[1] == 0

    with pytest.raises(ValueError, match="supported, textured"):
        ranking_loss(
            positive, negative, torch.ones(2), torch.zeros(2, dtype=torch.bool)
        )


def _geometry_gradient_control(device):
    torch.manual_seed(631)
    model = PatchDistortionEnergy(width=16).to(device)
    photo = torch.rand(1, 3, 64, 64, device=device)
    mapping = identity_mapping(64, 64, device=device).requires_grad_()
    centers = torch.tensor([[[0.45, 0.4], [0.6, 0.6]]], device=device)
    affine = torch.eye(2, device=device)[None, None].expand(1, 2, -1, -1)
    material = patch_material_grid(centers, affine, side=32, span=0.3)
    patches, supported = sampled_patches(photo, mapping, material)
    energy = model(patches.flatten(0, 1)).mean()
    energy.backward()
    assert supported.all()
    assert torch.isfinite(energy)
    assert mapping.grad.abs().sum() > 0
    assert torch.isfinite(mapping.grad).all()
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_energy_backpropagates_to_geometry_and_its_own_parameters():
    _geometry_gradient_control("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_energy_backpropagates_to_geometry():
    _geometry_gradient_control("cuda")
