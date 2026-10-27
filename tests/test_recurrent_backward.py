import numpy as np
import pytest
import torch

from oneshotscan.geometry.recurrent import (
    RecurrentBackwardNet,
    RecurrentMapConfig,
    load_recurrent_checkpoint,
    save_recurrent_checkpoint,
)


def small_model():
    return RecurrentBackwardNet(
        RecurrentMapConfig(input_size=128, grid_rows=13, grid_cols=9, iterations=3)
    )


def activate_updates(model):
    torch.nn.init.normal_(model.coarse.weight, std=0.002)
    torch.nn.init.normal_(model.update.output[-1].weight, std=0.01)


def test_zero_initialization_preserves_the_complete_material_domain():
    model = small_model().eval()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        xy, shape = model(rgb, mask)

    assert xy.shape == (2, 2, 13, 9)
    assert shape.shape == (2, 3, 13, 9)
    torch.testing.assert_close(xy, model.material.expand_as(xy), rtol=0, atol=0)
    torch.testing.assert_close(shape, torch.zeros_like(shape), rtol=0, atol=0)
    assert int(xy.numel() + shape.numel()) != int(rgb.numel())


def test_rgb_background_cannot_influence_geometry():
    model = small_model().eval()
    activate_updates(model)
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.zeros(1, 1, 128, 128)
    mask[:, :, 15:113, 20:110] = 1
    changed = rgb * mask + (1 - mask) * torch.rand_like(rgb)

    with torch.no_grad():
        first = model(rgb, mask)
        second = model(changed, mask)

    for actual, expected in zip(second, first):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cached_encoding_matches_forward_and_updates_are_shared():
    model = small_model().eval()
    activate_updates(model)
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        encoding = model.encode(rgb, mask)
        stages = model.refine(encoding)
        xy, shape = model(rgb, mask)

    assert len(stages) == model.config.iterations
    torch.testing.assert_close(torch.cat((xy, shape), dim=1), stages[-1])
    assert not torch.equal(stages[0], stages[-1])
    assert len([name for name, _ in model.named_modules() if name == "update"]) == 1


def test_mapping_gradients_reach_the_cached_rgb_encoder():
    model = small_model().train()
    activate_updates(model)
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    xy, shape = model(rgb, mask)
    loss = (xy - model.material - 0.03).square().mean() + shape.square().mean()
    loss.backward()
    weight = next(model.encoder.blocks[0].parameters())
    assert weight.grad is not None
    assert torch.isfinite(weight.grad).all()
    assert weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip_retains_config_weights_and_provenance(tmp_path):
    model = small_model().eval()
    activate_updates(model)
    path = tmp_path / "recurrent.pt"
    metadata = {
        "input_contract": "ordinary RGB only",
        "training_sources": ["doc3d", "uvdoc-raw"],
    }
    save_recurrent_checkpoint(path, model, metadata)
    actual, actual_metadata = load_recurrent_checkpoint(path)
    assert actual.config == model.config
    assert actual_metadata == metadata
    assert not path.with_suffix(".pt.tmp").exists()

    for name, tensor in actual.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)


def test_invalid_input_shape_is_rejected():
    model = small_model()

    with pytest.raises(ValueError, match="configured RGB"):
        model(torch.rand(1, 3, 64, 64), torch.ones(1, 1, 64, 64))


@pytest.mark.parametrize(
    "settings",
    [
        {"input_size": 64},
        {"grid_rows": True},
        {"grid_cols": 2},
        {"iterations": 0},
        {"iterations": 9},
        {"hidden_channels": 7},
        {"feature_channels": 65},
        {"image_latent": 32},
        {"maximum_update": 0},
        {"maximum_update": float("nan")},
    ],
)
def test_invalid_config_is_rejected(settings):
    with pytest.raises(ValueError, match="Invalid recurrent"):
        RecurrentMapConfig(**settings)


def test_nonzero_recurrent_model_onnx_predictions_match(tmp_path):
    onnx = pytest.importorskip("onnx")
    runtime = pytest.importorskip("onnxruntime")
    model = small_model().eval()
    activate_updates(model)
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)
    path = tmp_path / "mapping.onnx"
    torch.onnx.export(
        model,
        (rgb, mask),
        str(path),
        opset_version=17,
        input_names=["rgb", "mask"],
        output_names=["source_xy", "relative_xyz"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    session = runtime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    exported = session.run(None, {"rgb": rgb.numpy(), "mask": mask.numpy()})

    with torch.no_grad():
        expected = model(rgb, mask)

    for actual, target in zip(exported, expected):
        np.testing.assert_allclose(actual, target.numpy(), atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_recurrent_warp_backward_is_cuda_deterministic():
    torch.use_deterministic_algorithms(True)

    try:
        model = small_model().cuda().train()
        activate_updates(model)
        rgb = torch.rand(2, 3, 128, 128, device="cuda")
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        xy, shape = model(rgb, mask)
        (xy.square().mean() + shape.square().mean()).backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
    finally:
        torch.use_deterministic_algorithms(False)
