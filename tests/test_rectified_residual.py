import sys

import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseForwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.rectified_residual import (
    RectifiedResidualConfig,
    RectifiedResidualMap,
)


def small_coarse():
    return DenseBackwardUNet(
        DenseMapConfig(input_size=128, grid_rows=9, grid_cols=7, base_channels=16)
    )


def small_residual(input_size=128):
    return RectifiedResidualMap(
        small_coarse(),
        RectifiedResidualConfig(
            input_size=input_size,
            grid_rows=17,
            grid_cols=13,
            base_channels=16,
        ),
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"input_size": 127},
        {"input_size": 128.0},
        {"input_size": 1056},
        {"grid_rows": 2},
        {"grid_cols": True},
        {"base_channels": 17},
        {"maximum_displacement": 0},
        {"maximum_displacement": float("nan")},
        {"maximum_displacement": True},
    ],
)
def test_rejects_invalid_residual_configuration(settings):
    with pytest.raises(ValueError, match="configuration"):
        RectifiedResidualConfig(**settings)


def test_condition_has_all_thirteen_channels_and_zero_head_preserves_coarse():
    model = small_residual().eval()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        condition, base = model.coarse_condition(image, mask)
        xy, shape = model(image, mask)

    assert condition.shape == (2, 13, 128, 128)
    assert model.stem[0](condition).shape == (2, 52, 64, 64)
    assert xy.shape == (2, 2, 17, 13)
    assert shape.shape == (2, 3, 17, 13)
    assert torch.equal(torch.cat((xy, shape), dim=1), base)
    assert torch.isfinite(condition).all()
    assert model.describe_mapping()["learned_rgb_output"] is False


def test_background_is_masked_before_resizing_and_foreground_changes_condition():
    model = small_residual(input_size=256).eval()
    image = torch.rand(1, 3, 256, 256)
    mask = torch.zeros(1, 1, 256, 256)
    mask[..., 19:237, 31:225] = 1
    changed_background = image * mask + torch.rand_like(image) * (1 - mask)
    changed_foreground = image * (1 - mask) + (1 - image) * mask

    with torch.no_grad():
        condition, base = model.coarse_condition(image, mask)
        other_condition, other_base = model.coarse_condition(changed_background, mask)
        foreground_condition, _ = model.coarse_condition(changed_foreground, mask)

    assert torch.equal(condition, other_condition)
    assert torch.equal(base, other_base)
    assert not torch.equal(condition[:, :3], foreground_condition[:, :3])


def test_refinement_learns_and_coarse_weights_stay_frozen():
    torch.manual_seed(928)
    model = small_residual().train()
    image = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    coarse_before = {
        name: value.clone() for name, value in model.coarse.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.001,
    )

    with torch.no_grad():
        _, base = model.coarse_condition(image, mask)
        target = base + 0.01

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        field = model.training_predictions(image, mask)[-1]
        loss = (field - target).square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert model.field.weight.grad.abs().sum() > 0
        optimizer.step()

    assert not model.coarse.training
    assert model.stem[1].path[0].weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.coarse.parameters())
    assert all(not parameter.requires_grad for parameter in model.coarse.parameters())
    assert all(
        torch.equal(value, coarse_before[name])
        for name, value in model.coarse.state_dict().items()
    )


def test_residual_checkpoint_round_trip_uses_shared_dispatch(tmp_path):
    model = small_residual().eval()
    torch.nn.init.normal_(model.field.weight, std=0.002)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    checkpoint = tmp_path / "residual.pt"
    save_geometry_checkpoint(checkpoint, model, {"test_run": True})
    restored, metadata = load_dense_checkpoint(checkpoint)

    with torch.no_grad():
        expected = model(image, mask)
        actual = restored(image, mask)

    assert type(restored) is RectifiedResidualMap
    assert restored.config == model.config
    assert restored.coarse.config == model.coarse.config
    assert metadata == {"test_run": True}
    assert all(torch.equal(first, second) for first, second in zip(expected, actual))
    assert not restored.coarse.training
    assert all(
        not parameter.requires_grad for parameter in restored.coarse.parameters()
    )


def test_factory_requires_a_backward_coarse_checkpoint(tmp_path):
    checkpoint = tmp_path / "coarse.pt"
    save_dense_checkpoint(checkpoint, small_coarse(), {})
    model = create_geometry_model(
        "rectified-residual",
        input_size=128,
        dense_channels=16,
        coarse_checkpoint=checkpoint,
    )

    assert type(model) is RectifiedResidualMap

    with pytest.raises(ValueError, match="coarse checkpoint"):
        create_geometry_model("rectified-residual", input_size=128)

    with pytest.raises(ValueError, match="applies only"):
        create_geometry_model("unet", input_size=128, coarse_checkpoint=checkpoint)

    with pytest.raises(ValueError, match="own settings"):
        create_geometry_model(
            "rectified-residual",
            input_size=128,
            coarse_checkpoint=checkpoint,
            attention_layers=1,
        )

    with pytest.raises(ValueError, match="backward spatial U-Net"):
        RectifiedResidualMap(DenseForwardUNet(small_coarse().config))


def test_cli_forwards_the_required_coarse_checkpoint(monkeypatch):
    from oneshotscan.geometry import map_training

    received = {}

    def record_training(**arguments):
        received.update(arguments)
        return {"test_run": True}

    monkeypatch.setattr(map_training, "train_geometry", record_training)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "map_training",
            "--architecture",
            "rectified-residual",
            "--manifest",
            "manifest.json",
            "--boundary",
            "boundary.pt",
            "--native-rgb-root",
            "rgb",
            "--output",
            "experiment",
            "--coarse-checkpoint",
            "coarse.pt",
        ],
    )
    map_training.main()

    assert received["architecture"] == "rectified-residual"
    assert str(received["coarse_checkpoint"]) == "coarse.pt"


@pytest.mark.parametrize(
    "image_shape,mask_shape",
    [((1, 3, 128, 127), (1, 1, 128, 127)), ((1, 3, 128, 128), (1, 2, 128, 128))],
)
def test_invalid_input_shapes_raise(image_shape, mask_shape):
    model = small_residual()

    with pytest.raises(ValueError, match="configured RGB"):
        model(torch.rand(image_shape), torch.ones(mask_shape))
