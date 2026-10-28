import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.line_conditioned import LineConditionedResidualMap
from oneshotscan.geometry.line_field import (
    LineFieldConfig,
    LineFieldMap,
    save_line_field_checkpoint,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.rectified_residual import RectifiedResidualConfig
from oneshotscan.geometry.straight_field import (
    StraightFieldConfig,
    StraightFieldMap,
    save_straight_field_checkpoint,
)


def detector(input_size=128, kind="horizontal"):
    coarse = DenseBackwardUNet(
        DenseMapConfig(
            input_size=128, grid_rows=9, grid_cols=7, base_channels=16
        )
    )
    model_type, config_type = {
        "horizontal": (LineFieldMap, LineFieldConfig),
        "unoriented": (StraightFieldMap, StraightFieldConfig),
    }[kind]
    return model_type(
        coarse,
        config_type(
            input_size=input_size, grid_rows=17, grid_cols=13, base_channels=16
        ),
    )


def refiner(kind="horizontal"):
    return LineConditionedResidualMap(
        detector(kind=kind),
        RectifiedResidualConfig(
            input_size=128, grid_rows=17, grid_cols=13, base_channels=16
        ),
    )


def test_rejects_non_line_detector_and_different_input_sizes():
    with pytest.raises(ValueError, match="trained line-field"):
        LineConditionedResidualMap(torch.nn.Identity())

    with pytest.raises(ValueError, match="input sizes"):
        LineConditionedResidualMap(detector(), RectifiedResidualConfig())


def test_default_configuration_is_constructed_before_base_initialization():
    model = LineConditionedResidualMap(detector(input_size=512))
    assert model.config == RectifiedResidualConfig()
    assert model.detector.coarse is model.coarse


def test_condition_exposes_predicted_evidence_and_preserves_initial_geometry():
    model = refiner().eval()
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    with torch.no_grad():
        model.detector.field.bias[0] = 0.3
        model.detector.field.bias[1] = -0.4
        condition, base = model.coarse_condition(image, mask)
        xy, shape = model(image, mask)

    assert condition.shape == (1, 15, 128, 128)
    expected_slope = (
        torch.tanh(torch.tensor(0.3)) * model.detector.config.maximum_slope
    )
    expected_confidence = torch.sigmoid(torch.tensor(-0.4))
    torch.testing.assert_close(
        condition[:, 13], torch.full_like(condition[:, 13], expected_slope)
    )
    torch.testing.assert_close(
        condition[:, 14], torch.full_like(condition[:, 14], expected_confidence)
    )
    torch.testing.assert_close(
        torch.cat((xy, shape), dim=1), base, rtol=0, atol=0
    )
    assert model.describe_mapping()["learned_rgb_output"] is False


@pytest.mark.parametrize("kind", ("horizontal", "unoriented"))
def test_refiner_trains_while_detector_and_coarse_remain_bitexact(kind):
    model = refiner(kind).train()
    assert not model.detector.training
    assert not model.coarse.training
    before = {
        name: value.clone()
        for name, value in model.detector.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        (
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        lr=0.001,
    )
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        xy, shape = model(image, mask)
        loss = xy.square().mean() + shape.square().mean()
        loss.backward()
        assert torch.isfinite(model.field.weight.grad).all()
        assert all(
            parameter.grad is None for parameter in model.detector.parameters()
        )
        optimizer.step()

    assert next(model.stem.parameters()).grad.abs().sum() > 0

    for name, value in model.detector.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_checkpoint_and_factory_require_the_trained_line_model(tmp_path):
    model = refiner().eval()
    checkpoint = tmp_path / "followup.pt"
    save_geometry_checkpoint(checkpoint, model, {"test": "line-conditioned"})
    restored, metadata = load_dense_checkpoint(checkpoint)
    assert type(restored) is LineConditionedResidualMap
    assert metadata == {"test": "line-conditioned"}
    assert restored.detector.coarse is restored.coarse

    for name, value in model.state_dict().items():
        torch.testing.assert_close(
            value, restored.state_dict()[name], rtol=0, atol=0
        )

    line_checkpoint = tmp_path / "line.pt"
    save_line_field_checkpoint(line_checkpoint, model.detector, {})
    fresh = create_geometry_model(
        "line-followup",
        input_size=128,
        dense_channels=16,
        coarse_checkpoint=line_checkpoint,
    )
    assert type(fresh) is LineConditionedResidualMap

    for name, value in model.detector.state_dict().items():
        torch.testing.assert_close(
            value, fresh.detector.state_dict()[name], rtol=0, atol=0
        )

    coarse_checkpoint = tmp_path / "coarse.pt"
    save_dense_checkpoint(coarse_checkpoint, model.coarse, {})

    with pytest.raises(ValueError, match="line-field checkpoint"):
        create_geometry_model(
            "line-followup",
            input_size=128,
            dense_channels=16,
            coarse_checkpoint=coarse_checkpoint,
        )


def test_unoriented_condition_preserves_direction_and_initial_geometry():
    model = refiner("unoriented").eval()
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    with torch.no_grad():
        model.detector.field.bias.copy_(torch.tensor([3.0, 4.0, -0.4]))
        condition, base = model.coarse_condition(image, mask)
        xy, shape = model(image, mask)

    assert condition.shape == (1, 16, 128, 128)
    torch.testing.assert_close(
        condition[:, 13], torch.full_like(condition[:, 13], 0.6)
    )
    torch.testing.assert_close(
        condition[:, 14], torch.full_like(condition[:, 14], 0.8)
    )
    torch.testing.assert_close(
        condition[:, 15],
        torch.full_like(condition[:, 15], torch.sigmoid(torch.tensor(-0.4))),
    )
    torch.testing.assert_close(
        torch.cat((xy, shape), dim=1), base, rtol=0, atol=0
    )
    assert model.describe_mapping()["detector_kind"] == "unoriented"
    assert model.describe_mapping()["learned_rgb_output"] is False


def test_unoriented_checkpoint_roundtrip_and_factory(tmp_path):
    model = refiner("unoriented").eval()
    checkpoint = tmp_path / "straight-followup.pt"
    save_geometry_checkpoint(checkpoint, model, {"test": "unoriented"})
    restored, metadata = load_dense_checkpoint(checkpoint)
    assert restored.detector_kind == "unoriented"
    assert type(restored.detector) is StraightFieldMap
    assert restored.detector.coarse is restored.coarse
    assert metadata == {"test": "unoriented"}

    for name, value in model.state_dict().items():
        torch.testing.assert_close(
            value, restored.state_dict()[name], rtol=0, atol=0
        )

    detector_checkpoint = tmp_path / "straight-field.pt"
    save_straight_field_checkpoint(detector_checkpoint, model.detector, {})
    fresh = create_geometry_model(
        "straight-followup",
        input_size=128,
        dense_channels=16,
        coarse_checkpoint=detector_checkpoint,
    )
    assert fresh.detector_kind == "unoriented"
    assert fresh.condition_channels == 16

    for name, value in model.detector.state_dict().items():
        torch.testing.assert_close(
            value, fresh.detector.state_dict()[name], rtol=0, atol=0
        )

    with pytest.raises(ValueError, match="line-field checkpoint"):
        create_geometry_model(
            "line-followup",
            input_size=128,
            dense_channels=16,
            coarse_checkpoint=detector_checkpoint,
        )


def test_legacy_horizontal_checkpoint_and_unknown_detector_kind(tmp_path):
    checkpoint = tmp_path / "legacy.pt"
    save_geometry_checkpoint(checkpoint, refiner().eval(), {})
    payload = torch.load(checkpoint, weights_only=True)
    payload.pop("detector_kind")
    torch.save(payload, checkpoint)
    restored, _ = load_dense_checkpoint(checkpoint)
    assert restored.detector_kind == "horizontal"
    assert restored.condition_channels == 15

    payload["detector_kind"] = "unsupported"
    torch.save(payload, checkpoint)

    with pytest.raises(ValueError, match="detector kind"):
        load_dense_checkpoint(checkpoint)
