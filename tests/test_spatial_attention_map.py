import numpy as np
import pytest
import torch

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseForwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
    save_dense_checkpoint,
)
from oneshotscan.geometry.map_training import create_geometry_model
from oneshotscan.geometry.spatial_attention import SpatialGlobalContext


def test_global_context_couples_distant_spatial_tokens_and_has_finite_gradients():
    torch.manual_seed(823)
    context = SpatialGlobalContext(16, 4, layers=2, position="xy")
    features = torch.rand(2, 16, 4, 4, requires_grad=True)
    changed = features.detach().clone()
    changed[:, 0, 0, 0] += 2
    first = context(features)
    second = context(changed)
    assert (first[..., -1, -1] - second[..., -1, -1]).abs().max() > 1e-5
    first.square().mean().backward()
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in context.parameters()
    )
    assert all(p.grad.abs().sum() > 0 for p in context.parameters())


def test_position_ablation_controls_spatial_permutation_equivariance():
    torch.manual_seed(829)
    features = torch.rand(1, 16, 4, 4)
    permutation = torch.randperm(16)
    permuted = features.flatten(2)[:, :, permutation].reshape_as(features)

    for position in ("none", "xy"):
        context = SpatialGlobalContext(16, 4, layers=2, position=position)
        first = context(features).flatten(2)[:, :, permutation]
        second = context(permuted).flatten(2)

        if position == "none":
            torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)
        else:
            assert (first - second).abs().max() > 1e-3


@pytest.mark.parametrize("model_type", [DenseBackwardUNet, DenseForwardUNet])
def test_contextual_maps_use_foreground_only_and_checkpoint_roundtrip(
    tmp_path, model_type
):
    torch.manual_seed(839)
    config = DenseMapConfig(
        input_size=128,
        grid_rows=13,
        grid_cols=9,
        base_channels=16,
        attention_layers=2,
        attention_position="xy",
        coordinate_channels=True,
    )
    model = model_type(config).eval()
    head = model.field[0] if isinstance(model, DenseForwardUNet) else model.field
    torch.nn.init.normal_(head.weight, std=0.003)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[..., 8:119, 13:113] = 1
    changed = image * mask + torch.rand_like(image) * (1 - mask)

    with torch.no_grad():
        expected = model(image, mask)
        background_changed = model(changed, mask)

    for first, second in zip(expected, background_changed):
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    checkpoint = tmp_path / "context.pt"
    save_dense_checkpoint(
        checkpoint, model, {"training_sources": ["doc3d", "uvdoc-raw"]}
    )
    restored, metadata = load_dense_checkpoint(checkpoint)
    assert type(restored) is model_type
    assert restored.config == config
    assert metadata["training_sources"] == ["doc3d", "uvdoc-raw"]

    with torch.no_grad():
        actual = restored(image, mask)

    for first, second in zip(expected, actual):
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    description = restored.describe_mapping()
    assert description["coordinate_positional_encoding_used"]
    assert description["global_spatial_attention_layers"] == 2
    assert description["coordinate_channels"]
    assert not description["global_image_vector_used"]
    assert not description["coordinate_query_model_used"]


def test_old_direct_checkpoint_configuration_loads_with_unchanged_default_behavior(
    tmp_path,
):
    config = DenseMapConfig(input_size=128, base_channels=16)
    model = DenseBackwardUNet(config).eval()
    checkpoint = tmp_path / "old.pt"
    save_dense_checkpoint(checkpoint, model, {})
    payload = torch.load(checkpoint, weights_only=False)

    for field in ("attention_layers", "attention_position", "coordinate_channels"):
        payload["config"].pop(field)

    torch.save(payload, checkpoint)
    restored, _ = load_dense_checkpoint(checkpoint)
    assert restored.config == config
    assert set(restored.state_dict()) == set(model.state_dict())

    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(
            parameter, restored.state_dict()[name], atol=0, rtol=0
        )


def test_factory_exposes_direct_context_settings_and_rejects_them_for_recurrence():
    model = create_geometry_model(
        "unet-forward",
        input_size=128,
        dense_channels=16,
        attention_layers=2,
        attention_position="xy",
        coordinate_channels=True,
    )
    assert model.config.attention_layers == 2
    assert model.config.coordinate_channels

    with pytest.raises(ValueError, match="require a direct U-Net"):
        create_geometry_model("recurrent", attention_layers=2)


@pytest.mark.parametrize(
    "settings",
    [
        {"attention_layers": True},
        {"attention_layers": -1},
        {"attention_layers": 7},
        {"attention_position": "xy"},
        {"attention_layers": 2, "attention_position": "fourier-unsupported"},
        {"coordinate_channels": 1},
    ],
)
def test_invalid_dense_context_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="Invalid direct sampling-map"):
        DenseMapConfig(**settings)


def test_nonzero_global_context_onnx_matches_pytorch(tmp_path):
    pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    model = DenseForwardUNet(
        DenseMapConfig(
            input_size=128,
            base_channels=16,
            attention_layers=2,
            attention_position="xy",
            coordinate_channels=True,
        )
    ).eval()
    torch.nn.init.normal_(model.field[0].weight, std=0.003)
    image = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    checkpoint = tmp_path / "context.onnx"
    torch.onnx.export(
        model,
        (image, mask),
        checkpoint,
        input_names=["image", "mask"],
        output_names=["coordinates", "shape"],
        opset_version=17,
        dynamo=False,
    )
    session = runtime.InferenceSession(
        str(checkpoint), providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {"image": image.numpy(), "mask": mask.numpy()})

    with torch.no_grad():
        expected = model(image, mask)

    for first, second in zip(actual, expected):
        np.testing.assert_allclose(first, second.numpy(), atol=3e-6, rtol=3e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("model_type", [DenseBackwardUNet, DenseForwardUNet])
def test_contextual_map_cuda_gradients_are_finite_and_deterministic(model_type):
    torch.manual_seed(853)
    model = model_type(
        DenseMapConfig(
            input_size=128,
            base_channels=16,
            attention_layers=2,
            attention_position="xy",
            coordinate_channels=True,
        )
    ).cuda()
    head = model.field[0] if isinstance(model, DenseForwardUNet) else model.field
    torch.nn.init.normal_(head.weight, std=0.003)
    image = torch.rand(2, 3, 128, 128, device="cuda")
    mask = torch.ones(2, 1, 128, 128, device="cuda")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    gradients = []

    try:
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            prediction = model.training_predictions(image, mask)[0]
            prediction.square().mean().backward()
            values = [
                parameter.grad.detach().clone() for parameter in model.parameters()
            ]
            assert all(torch.isfinite(value).all() for value in values)
            gradients.append(values)
    finally:
        torch.use_deterministic_algorithms(previous)

    for first, second in zip(*gradients):
        torch.testing.assert_close(first, second, atol=0, rtol=0)
