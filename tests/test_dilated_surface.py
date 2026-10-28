import ast
import inspect

import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.dilated_surface import DilatedSurfaceMap
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    mapping_loss,
    save_geometry_checkpoint,
    surface_normal_loss,
    train_geometry,
)


def small_model(**settings):
    return DilatedSurfaceMap(
        DenseMapConfig(
            input_size=128,
            grid_rows=13,
            grid_cols=9,
            base_channels=16,
            **settings,
        )
    )


def supervised_batch(model):
    xy = model.material.clone()
    shape = torch.cat((xy - 0.5, 0.1 * xy[:, :1]), dim=1)
    return {
        "canonical_xy": xy.permute(0, 2, 3, 1),
        "canonical_xyz": shape.permute(0, 2, 3, 1),
        "unit_to_photo": torch.eye(3)[None],
        "photo_hw": torch.tensor([[320, 320]]),
    }


@pytest.mark.parametrize("coordinate_channels", [False, True])
def test_spatial_heads_receive_only_foreground_rgb(coordinate_channels):
    model = small_model(coordinate_channels=coordinate_channels).eval()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 12:110, 15:118] = 1
    modified = rgb * mask + torch.rand_like(rgb) * (1 - mask)

    with torch.no_grad():
        xy, shape = model(rgb, mask)
        other_xy, other_shape = model(modified, mask)
        stages = model.training_predictions(rgb, mask)

    assert xy.shape == (2, 2, 13, 9)
    assert shape.shape == (2, 3, 13, 9)
    torch.testing.assert_close(xy, other_xy, rtol=0, atol=0)
    torch.testing.assert_close(shape, other_shape, rtol=0, atol=0)
    torch.testing.assert_close(stages[-1], torch.cat((xy, shape), dim=1))
    assert not model.describe_mapping()["annotation_inputs_used"]
    assert not model.describe_mapping()["global_image_vector_used"]


def test_both_heads_and_shared_spatial_encoder_train():
    model = small_model()
    batch = supervised_batch(model)
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    stages = model.training_predictions(rgb, mask)
    loss, components = mapping_loss(
        stages, batch, shape_weight=160, normal_weight=3, topology_weight=0.5
    )
    loss.backward()

    assert "surface_normal" in components

    for layer in (model.stem[0][0], model.position_head[-1], model.surface_head[-1]):
        gradient = layer.weight.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_loss_settings_change_the_requested_components_exactly():
    model = small_model()
    batch = supervised_batch(model)
    field = torch.cat((model.material + 0.01, torch.zeros(1, 3, 13, 9)), dim=1)
    baseline, parts = mapping_loss([field], batch)
    stronger, _ = mapping_loss([field], batch, shape_weight=160, normal_weight=3)
    normal = surface_normal_loss(
        field[:, 2:], batch["canonical_xyz"].permute(0, 3, 1, 2)
    )

    torch.testing.assert_close(
        stronger - baseline,
        158 * parts["relative_shape"] + 3 * normal,
    )
    assert stronger > baseline


def test_normal_loss_ignores_degenerate_annotation_tangents():
    prediction = torch.rand(1, 3, 13, 9, requires_grad=True)
    loss = surface_normal_loss(prediction, torch.zeros_like(prediction))
    loss.backward()

    assert loss == 0
    assert torch.isfinite(prediction.grad).all()


def test_matching_normal_directions_have_zero_loss():
    model = small_model()
    shape = supervised_batch(model)["canonical_xyz"].permute(0, 3, 1, 2)
    actual = surface_normal_loss(shape + 2, shape)

    torch.testing.assert_close(actual, torch.tensor(0.0), atol=1e-6, rtol=0)


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf"), True])
def test_invalid_surface_weights_are_rejected(weight):
    model = small_model()
    batch = supervised_batch(model)
    field = torch.cat((model.material, torch.zeros(1, 3, 13, 9)), dim=1)

    with pytest.raises(ValueError, match="Surface loss weights"):
        mapping_loss([field], batch, normal_weight=weight)


def test_train_geometry_passes_settings_into_the_backward_loss():
    tree = ast.parse(inspect.getsource(train_geometry))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "mapping_loss"
    ]

    assert len(calls) == 1
    settings = {keyword.arg: keyword.value for keyword in calls[0].keywords}

    for name in ("shape_weight", "normal_weight"):
        assert isinstance(settings[name], ast.Name)
        assert settings[name].id == name


@pytest.mark.parametrize(
    "save_checkpoint", [save_dense_checkpoint, save_geometry_checkpoint]
)
def test_checkpoint_roundtrip_and_architecture_dispatch(tmp_path, save_checkpoint):
    model = create_geometry_model("dilated-surface", input_size=128, dense_channels=16)
    metadata = {
        "training_sources": ["doc3d", "uvdoc-raw"],
        "relative_shape_weight": 160,
    }
    path = tmp_path / "surface.pt"
    save_checkpoint(path, model, metadata)
    loaded, restored_metadata = load_dense_checkpoint(path)

    assert type(loaded) is DilatedSurfaceMap
    assert loaded.config == model.config
    assert restored_metadata == metadata

    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, loaded.state_dict()[key], rtol=0, atol=0)


def test_attention_settings_and_wrong_image_shapes_are_rejected():
    with pytest.raises(ValueError, match="no attention"):
        small_model(attention_layers=1)

    with pytest.raises(ValueError, match="configured RGB"):
        small_model()(torch.rand(1, 3, 64, 64), torch.ones(1, 1, 64, 64))
