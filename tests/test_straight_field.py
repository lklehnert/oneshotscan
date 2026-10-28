import math

import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.rectified_residual import material_lattice
from oneshotscan.geometry.straight_field import (
    StraightFieldConfig,
    StraightFieldMap,
    straight_structure_evidence,
)


def detector():
    coarse = DenseBackwardUNet(
        DenseMapConfig(input_size=128, grid_rows=9, grid_cols=7, base_channels=16)
    )
    return StraightFieldMap(
        coarse,
        StraightFieldConfig(
            input_size=128,
            grid_rows=17,
            grid_cols=13,
            base_channels=16,
            trace_size=32,
            maximum_traces=8,
            fitting_size=9,
        ),
    )


def identity_batch(size=128):
    image = torch.ones(1, 3, size, size)
    image[:, :, size // 2 - 1 : size // 2 + 1, 8:-8] = 0.1
    material = material_lattice(size, size)
    return {
        "image": image,
        "mask": torch.ones(1, 1, size, size),
        "canonical_xy": material_lattice(9, 7).permute(0, 2, 3, 1),
        "canonical_xyz": torch.zeros(1, 9, 7, 3),
        "unit_to_photo": torch.eye(3)[None],
        "photo_hw": torch.tensor([[size, size]]),
        "material_uv": material,
        "label_support": torch.ones(1, 1, size, size),
    }


def constant_cues(angle):
    def cues(rgb):
        result = torch.ones(rgb.shape[0], 3, *rgb.shape[-2:], device=rgb.device)
        result[:, 0] = math.cos(2 * angle)
        result[:, 1] = math.sin(2 * angle)
        return result

    return cues


def test_white_texture_has_no_evidence():
    evidence = straight_structure_evidence(torch.ones(2, 3, 64, 64))
    torch.testing.assert_close(evidence, torch.zeros_like(evidence))


def test_proxy_distinguishes_horizontal_vertical_and_diagonal_rules():
    vertical, horizontal = torch.meshgrid(
        torch.arange(96), torch.arange(96), indexing="ij"
    )

    for angle in (0, math.pi / 2, math.pi / 4):
        distance = -(horizontal - 48) * math.sin(angle) + (vertical - 48) * math.cos(
            angle
        )
        image = torch.ones(1, 3, 96, 96)
        image[0, :, distance.abs() < 1.5] = 0.05
        cues = straight_structure_evidence(image)
        assert cues[0, 2, 48, 48] > 0.2
        direction = cues[0, :2, 48, 48]
        expected = torch.tensor([math.cos(2 * angle), math.sin(2 * angle)])
        assert torch.dot(direction, expected) > 0.95


@pytest.mark.parametrize(
    "changes",
    [
        {"trace_size": 16},
        {"maximum_traces": 0},
        {"minimum_confidence": float("nan")},
        {"fitting_size": 3},
    ],
)
def test_invalid_detector_configuration_is_rejected(changes):
    with pytest.raises(ValueError, match="straight-field configuration"):
        StraightFieldConfig(**changes)


def test_initial_geometry_is_identity_correction_and_foreground_gates_evidence():
    model = detector().eval()
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    mask[:, :, :32] = 0

    with torch.no_grad():
        direction, confidence, condition, base = model.predict_structure(image, mask)
        xy, shape = model(image, mask)

    assert direction.shape == (1, 2, 17, 13)
    assert confidence.shape == (1, 1, 17, 13)
    assert confidence[:, :, :4].max() == 0
    assert confidence.max() <= 0.5
    torch.testing.assert_close(
        torch.cat((xy, shape), dim=1), base, rtol=1e-5, atol=2e-6
    )
    assert model.describe_mapping()["learned_rgb_output"] is False
    assert (
        model.describe_mapping()["absolute_geometry_identified_by_straightness"]
        is False
    )


def test_training_supervision_uses_uv_jacobian_and_pixel_frame(monkeypatch):
    monkeypatch.setattr(
        "oneshotscan.geometry.straight_field.straight_structure_evidence",
        constant_cues(math.pi / 4),
    )
    model = detector()
    batch = identity_batch()
    condition = torch.zeros(1, 13, 128, 128)
    condition[:, 4:6] = material_lattice(128, 128)
    direction, confidence, valid = model.line_supervision(batch, condition)
    expected_angle = math.atan2(model.config.grid_rows - 1, model.config.grid_cols - 1)
    expected = torch.tensor(
        [math.cos(2 * expected_angle), math.sin(2 * expected_angle)]
    )
    torch.testing.assert_close(direction[0, :, 8, 6], expected, rtol=1e-5, atol=1e-5)
    assert valid.min() == 1
    assert confidence.min() == 1

    # A sheared material-V field rotates the observed direction by J^-1.
    batch["material_uv"][:, 1] -= 0.25 * batch["material_uv"][:, 0]
    direction, _, _ = model.line_supervision(batch, condition)
    expected_angle = math.atan2(
        1.25 * (model.config.grid_rows - 1), model.config.grid_cols - 1
    )
    expected = torch.tensor(
        [math.cos(2 * expected_angle), math.sin(2 * expected_angle)]
    )
    torch.testing.assert_close(direction[0, :, 8, 6], expected, rtol=1e-5, atol=1e-5)


def test_detector_receives_gradients_and_coarse_remains_frozen(monkeypatch):
    monkeypatch.setattr(
        "oneshotscan.geometry.straight_field.straight_structure_evidence",
        constant_cues(0.4),
    )
    model = detector().train()
    batch = identity_batch()
    before = {name: value.clone() for name, value in model.coarse.state_dict().items()}
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.001,
    )

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        stages, fields = model.training_predictions_with_lines(
            batch["image"], batch["mask"]
        )
        loss, components = model.line_loss(batch, fields)
        assert stages[0].shape == (1, 5, 17, 13)
        assert torch.isfinite(loss)
        assert components["line_supervision_coverage"] > 0
        loss.backward()
        optimizer.step()

    assert sum(parameter.grad.abs().sum() for parameter in model.stem.parameters()) > 0
    assert not model.coarse.training

    for name, value in model.coarse.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    assert all(parameter.grad is None for parameter in model.coarse.parameters())


def test_detector_checkpoint_and_training_factory_round_trip(tmp_path):
    model = detector().eval()
    path = tmp_path / "straight.pt"
    save_geometry_checkpoint(path, model, {"scope": "unit test"})
    loaded, metadata = load_dense_checkpoint(path)
    assert type(loaded) is StraightFieldMap
    assert loaded.config == model.config
    assert metadata == {"scope": "unit test"}

    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)

    coarse_path = tmp_path / "coarse.pt"
    save_dense_checkpoint(coarse_path, model.coarse, {})
    created = create_geometry_model(
        "straight-field",
        input_size=128,
        dense_channels=16,
        coarse_checkpoint=coarse_path,
    )
    assert type(created) is StraightFieldMap

    for name, value in model.coarse.state_dict().items():
        torch.testing.assert_close(
            created.coarse.state_dict()[name], value, rtol=0, atol=0
        )
