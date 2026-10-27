"""Crease continuity, supervision, inference isolation and checkpoint regressions."""

import math

import pytest
import torch

from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.fold_regions import (
    FoldRegionConfig,
    FoldRegionMap,
    crease_hinges,
    crease_supervision_loss,
    material_fold_target,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)


def small_model():
    return FoldRegionMap(
        FoldRegionConfig(
            input_size=128,
            base_channels=16,
            grid_rows=17,
            grid_cols=13,
            crease_count=4,
        )
    )


def material_grid(height=17, width=13):
    row, column = torch.meshgrid(
        torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij"
    )
    return torch.stack((column, row))[None]


@pytest.mark.parametrize(
    "settings",
    [
        {"crease_count": True},
        {"crease_count": 0},
        {"crease_count": 33},
        {"crease_width": 0},
        {"crease_width": float("nan")},
        {"crease_width": True},
        {"hinge_displacement": 0},
        {"hinge_displacement": float("inf")},
    ],
)
def test_invalid_configuration(settings):
    with pytest.raises(ValueError, match="crease-defined"):
        FoldRegionConfig(**settings)


def test_exact_hinge_has_shared_position_and_independent_one_sided_slopes():
    epsilon = 1e-4
    material = torch.tensor(
        [[[[0.5 - epsilon, 0.5, 0.5 + epsilon]], [[0.4, 0.4, 0.4]]]]
    )
    parameters = torch.tensor([[[0.0, 0.0, 20.0]]])
    hinges, probability = crease_hinges(material, parameters, 0.015)
    assert hinges[0, 0, 0, 1] == 0
    assert hinges[0, 0, 0, 0] == 0
    assert hinges[0, 0, 0, 2] == pytest.approx(epsilon, abs=3e-8)
    assert probability[0, 0, 0, 1] > 0.999

    # The detection Gaussian's width cannot blur the geometric crease.
    wider_hinges, _ = crease_hinges(material, parameters, 0.1)
    torch.testing.assert_close(wider_hinges, hinges, rtol=0, atol=0)


def test_crossing_creases_remain_finite_and_batched():
    material = material_grid()
    parameters = torch.tensor(
        [[[0, 0, 2], [math.pi / 2, 0.1, 1]], [[0.5, 0.2, 0], [1, -0.2, 3]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    hinges, probability = crease_hinges(material, parameters, 0.02)
    assert hinges.shape == (2, 2, 17, 13)
    assert probability.shape == (2, 1, 17, 13)
    assert ((probability >= 0) & (probability <= 1)).all()
    (hinges.sum() + probability.sum()).backward()
    assert torch.isfinite(parameters.grad).all()


def test_fold_target_distinguishes_plane_and_crease_without_degenerate_labels():
    material = material_grid(33, 33)
    plane = torch.cat((material, torch.zeros_like(material[:, :1])), dim=1)
    target, valid = material_fold_target(plane)
    assert valid.all()
    assert target.max() == 0

    folded = plane.clone()
    folded[:, 2] = 2 * FOLD_HEIGHT * (material[:, 0] - 0.5).relu()
    target, valid = material_fold_target(folded)
    assert target[:, :, :, 15:18].max() > 0.9
    assert target[:, :, :, :10].max() == 0
    assert valid.all()

    degenerate, valid = material_fold_target(torch.zeros_like(plane))
    assert not valid.any()
    assert degenerate.max() == 0
    assert crease_supervision_loss(torch.full_like(target, 0.5), plane).isfinite()
    assert (
        crease_supervision_loss(torch.full_like(target, 0.5), torch.zeros_like(plane))
        == 0
    )


FOLD_HEIGHT = 0.5


def test_initialization_is_identity_for_multiple_foregrounds():
    model = small_model().eval()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    stages, folds = model.training_predictions_with_folds(image, mask)
    xy, shape = model(image, mask)
    torch.testing.assert_close(xy, model.material.expand(2, -1, -1, -1))
    assert shape.abs().max() == 0
    torch.testing.assert_close(stages[-1][:, :2], xy)
    assert folds.shape == (2, 1, 17, 13)
    assert torch.isfinite(folds).all()


def test_inference_ignores_all_background_rgb_and_uses_no_fold_annotation():
    torch.manual_seed(7)
    model = small_model().eval()

    with torch.no_grad():
        model.field.weight.normal_(std=0.001)
        model.crease_encoder[-1].weight.normal_(std=0.001)

    image = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 12:116, 24:104] = 1
    changed = image * mask + 100 * (1 - mask)
    before = model(image, mask)
    after = model(changed, mask)

    for first, second in zip(before, after):
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    description = model.describe_mapping()
    assert description["crease_detection_field_softens_mapping"] is False
    assert description["rectifier_representation"] == "sampled material lattice"


def test_geometry_and_fold_losses_train_both_heads():
    model = small_model()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    stages, folds = model.training_predictions_with_folds(image, mask)
    target_xy = model.material.expand(2, -1, -1, -1)
    target_shape = torch.cat((target_xy, 0.2 * target_xy[:, :1]), dim=1)
    loss = (stages[-1][:, :2] - target_xy - 0.01).square().mean()
    loss = loss + 0.2 * crease_supervision_loss(folds, target_shape)
    loss.backward()

    assert model.field.weight.grad.abs().sum() > 0
    assert model.crease_encoder[-1].weight.grad.abs().sum() > 0
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_checkpoint_and_factory_keep_region_configuration(tmp_path):
    model = create_geometry_model("fold-regions", input_size=128, dense_channels=16)
    assert isinstance(model, FoldRegionMap)
    assert model.config.grid_hw == (177, 121)
    checkpoint = tmp_path / "folds.pt"
    save_geometry_checkpoint(
        checkpoint, model, {"training_sources": ["doc3d", "uvdoc-raw"]}
    )
    loaded, metadata = load_dense_checkpoint(checkpoint)
    assert type(loaded) is FoldRegionMap
    assert loaded.config == model.config
    assert metadata["training_sources"] == ["doc3d", "uvdoc-raw"]

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[name], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_deterministic_cuda_training_step():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = small_model().cuda()
        image = torch.rand(2, 3, 128, 128, device="cuda")
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        stages, folds = model.training_predictions_with_folds(image, mask)
        target = torch.cat(
            (
                model.material.expand(2, -1, -1, -1),
                model.material[:, :1].expand(2, -1, -1, -1),
            ),
            dim=1,
        )
        loss = stages[-1].square().mean() + crease_supervision_loss(folds, target)
        loss.backward()
        assert torch.isfinite(loss)
        assert model.crease_encoder[-1].weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
