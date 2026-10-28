import pytest
import torch
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.line_field import (
    DirectionIntegrator,
    LineFieldConfig,
    LineFieldMap,
    horizontal_structure_evidence,
    monotone_vertical_warp,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.rectified_residual import material_lattice


def small_model():
    coarse = DenseBackwardUNet(
        DenseMapConfig(input_size=128, grid_rows=9, grid_cols=7, base_channels=16)
    )
    return LineFieldMap(
        coarse,
        LineFieldConfig(input_size=128, grid_rows=9, grid_cols=7, base_channels=16),
    )


def identity_batch(batch_size=2):
    material = material_lattice(9, 7)
    xy = material.permute(0, 2, 3, 1).expand(batch_size, -1, -1, -1)
    xyz = torch.cat((material, torch.zeros_like(material[:, :1])), dim=1)
    image = torch.ones(batch_size, 3, 128, 128)
    image[..., 30:33, 10:118] = 0.1
    image[..., 70:73, 10:118] = 0.1
    return {
        "image": image,
        "mask": torch.ones(batch_size, 1, 128, 128),
        "canonical_xy": xy,
        "canonical_xyz": xyz.permute(0, 2, 3, 1).expand(batch_size, -1, -1, -1),
        "unit_to_photo": torch.eye(3)[None].expand(batch_size, -1, -1),
        "photo_hw": torch.tensor([[128, 128]]).expand(batch_size, -1),
        "material_uv": material_lattice(128, 128).expand(batch_size, -1, -1, -1),
        "label_support": torch.ones(batch_size, 1, 128, 128),
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"input_size": 130},
        {"input_size": True},
        {"grid_rows": 2},
        {"base_channels": 3},
        {"maximum_slope": float("nan")},
        {"integration_ridge": 0},
        {"maximum_displacement": -1},
        {"vertical_smoothing": -1},
    ],
)
def test_line_configuration_rejects_invalid_values(changes):
    with pytest.raises(ValueError, match="line-field configuration"):
        LineFieldConfig(**changes)


def test_cosine_solver_satisfies_its_discrete_equation_and_has_gradients():
    torch.manual_seed(731)
    integrator = DirectionIntegrator(13, 11, 0.003, 0.2)
    slope = torch.randn(2, 1, 13, 11, requires_grad=True)
    confidence = torch.sigmoid(torch.randn_like(slope))
    displacement = integrator(slope, confidence)
    horizontal = displacement[..., 1:] - displacement[..., :-1]
    vertical = displacement[..., 1:, :] - displacement[..., :-1, :]
    lhs = (
        0.003 * displacement
        + F.pad(horizontal, (1, 0))
        - F.pad(horizontal, (0, 1))
        + 0.2 * (F.pad(vertical, (0, 0, 1, 0)) - F.pad(vertical, (0, 0, 0, 1)))
    )
    direction = slope * (0.1 + 0.9 * confidence)
    edges = 0.5 * (direction[..., 1:] + direction[..., :-1]) / 10
    rhs = F.pad(edges, (1, 0)) - F.pad(edges, (0, 1))
    torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=2e-7)
    displacement.square().mean().backward()

    assert torch.isfinite(slope.grad).all()
    assert slope.grad.abs().sum() > 0

    with pytest.raises(ValueError, match="matching B1HW fields"):
        integrator(slope, confidence[..., :-1])


def test_zero_direction_preserves_identity_and_monotone_projection_keeps_edges():
    integrator = DirectionIntegrator(13, 11, 0.001, 0.1)
    zeros = torch.zeros(2, 1, 13, 11)
    displacement = integrator(zeros, torch.ones_like(zeros))
    torch.testing.assert_close(displacement, zeros, rtol=0, atol=0)
    warp = monotone_vertical_warp(displacement, 0.12)
    torch.testing.assert_close(warp, material_lattice(13, 11).expand(2, -1, -1, -1))

    extreme = torch.randn_like(zeros) * 100
    warp = monotone_vertical_warp(extreme, 0.12)
    torch.testing.assert_close(warp[:, 1, 0], torch.zeros(2, 11))
    torch.testing.assert_close(warp[:, 1, -1], torch.ones(2, 11))
    assert (warp[:, 1, 1:] > warp[:, 1, :-1]).all()
    assert warp.min() >= 0
    assert warp.max() <= 1


def test_horizontal_structure_targets_favor_horizontal_bands_over_vertical_rules():
    blank = torch.ones(1, 3, 128, 128)
    horizontal = blank.clone()
    horizontal[..., 56:60, 20:108] = 0
    vertical = blank.clone()
    vertical[..., 20:108, 56:60] = 0
    assert horizontal_structure_evidence(blank).max() == 0
    horizontal_evidence = horizontal_structure_evidence(horizontal)
    vertical_evidence = horizontal_structure_evidence(vertical)
    assert horizontal_evidence.mean() > 2 * vertical_evidence.mean()
    assert horizontal_evidence[..., 55:61, 30:98].max() > 0.5


def test_initial_map_is_coarse_and_coarse_stays_frozen():
    model = small_model().eval()
    batch = identity_batch()

    with torch.no_grad():
        expected = model.coarse(batch["image"], batch["mask"])
        actual = model(batch["image"], batch["mask"])

    for coarse, refined in zip(expected, actual, strict=True):
        resized = F.interpolate(
            coarse,
            size=model.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )
        torch.testing.assert_close(refined, resized, rtol=1e-5, atol=1e-6)

    model.train()
    assert model.training
    assert not model.coarse.training
    assert all(not parameter.requires_grad for parameter in model.coarse.parameters())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA runtime required"
            ),
        ),
    ],
)
def test_line_supervision_and_optimizer_are_finite_without_coarse_gradients(device):
    model = small_model().to(device).train()
    batch = {name: value.to(device) for name, value in identity_batch().items()}
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.001,
    )
    before = {name: value.clone() for name, value in model.coarse.state_dict().items()}

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        stages, line_fields = model.training_predictions_with_lines(
            batch["image"], batch["mask"]
        )
        loss, components = model.line_loss(batch, line_fields)
        target = model.material.expand(2, -1, -1, -1)
        loss = loss + (stages[-1][:, :2] - target).square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert components["line_supervision_coverage"] > 0
        assert all(torch.is_tensor(value) for value in components.values())
        assert torch.isfinite(model.field.weight.grad).all()
        optimizer.step()

    assert next(model.stem.parameters()).grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.coarse.parameters())

    for name, value in model.coarse.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_line_checkpoint_and_shared_factory_round_trip(tmp_path):
    model = small_model().eval()
    checkpoint = tmp_path / "line-field.pt"
    metadata = {"input_contract": "ordinary RGB only", "trial": "horizontal-lines"}
    save_geometry_checkpoint(checkpoint, model, metadata)
    recovered, actual_metadata = load_dense_checkpoint(checkpoint)
    assert type(recovered) is LineFieldMap
    assert actual_metadata == metadata
    assert recovered.config == model.config

    batch = identity_batch(1)

    with torch.no_grad():
        expected = model(batch["image"], batch["mask"])
        actual = recovered(batch["image"], batch["mask"])

    for original, restored in zip(expected, actual, strict=True):
        torch.testing.assert_close(original, restored, rtol=0, atol=0)

    coarse_checkpoint = tmp_path / "coarse.pt"
    save_dense_checkpoint(coarse_checkpoint, model.coarse, {})
    created = create_geometry_model(
        "line-field",
        input_size=128,
        dense_channels=16,
        coarse_checkpoint=coarse_checkpoint,
    )
    assert type(created) is LineFieldMap

    with pytest.raises(ValueError, match="coarse checkpoint"):
        create_geometry_model("line-field", input_size=128, dense_channels=16)
