import numpy as np
import pytest
import torch

from oneshotscan.geometry.connection_rgb import (
    ConnectionRGB,
    ConnectionRGBConfig,
    initial_feature_hash,
    load_connection_rgb,
    save_connection_rgb,
)


@pytest.mark.parametrize("mode", ["connection", "coordinate-control"])
def test_rgb_geometry_has_only_declared_connection_gauge_and_aspect_outputs(mode):
    model = ConnectionRGB(ConnectionRGBConfig(input_edge=128, mode=mode))
    outputs = model(torch.rand(2, 3, 128, 128))
    suffix = (3, 2) if mode == "connection" else (2,)
    assert outputs[0].shape == (2, 33, 25, *suffix)
    assert outputs[1].shape == (2, 3, 2)
    assert outputs[2].shape == (2,)
    assert model.describe()["generates_document_rgb"] is False
    assert not model.describe()["uses_frozen_coarse_model"]


def test_control_arms_share_only_explicitly_matched_initial_image_features():
    torch.manual_seed(30217)
    connection = ConnectionRGB(ConnectionRGBConfig(input_edge=128))
    torch.manual_seed(30217)
    control = ConnectionRGB(
        ConnectionRGBConfig(input_edge=128, mode="coordinate-control")
    )
    assert initial_feature_hash(connection) == initial_feature_hash(control)
    assert connection.geometry.out_features == 3 * control.geometry.out_features


def test_safe_checkpoint_and_trace_preserve_all_nonzero_heads(tmp_path):
    torch.manual_seed(14)
    model = ConnectionRGB(ConnectionRGBConfig(input_edge=128)).eval()

    with torch.no_grad():
        model.geometry.weight.normal_(0, 0.001)
        model.gauge.weight.normal_(0, 0.001)
        model.aspect.weight.normal_(0, 0.001)

    image = torch.rand(1, 3, 128, 128)
    path = tmp_path / "model.pt"
    save_connection_rgb(path, model)
    restored = load_connection_rgb(path).eval()
    traced = torch.jit.trace(restored, image)

    for expected, actual, exported in zip(model(image), restored(image), traced(image)):
        np.testing.assert_allclose(actual.detach(), expected.detach(), atol=1e-7)
        np.testing.assert_allclose(exported.detach(), expected.detach(), atol=1e-7)


@pytest.mark.parametrize(
    "configuration",
    [
        {"input_edge": 320},
        {"grid_rows": 3},
        {"mode": "query"},
        {"coefficient_scale": float("nan")},
    ],
)
def test_invalid_configuration_is_rejected(configuration):
    with pytest.raises(ValueError):
        ConnectionRGBConfig(**configuration)


def test_actual_coefficient_and_anchor_gradients_reach_new_image_features():
    model = ConnectionRGB(ConnectionRGBConfig(input_edge=128))

    with torch.no_grad():
        model.geometry.weight.normal_(0, 0.001)
        model.gauge.weight.normal_(0, 0.001)

    geometry, anchors, aspect = model(torch.rand(2, 3, 128, 128))
    loss = (geometry - 0.1).square().mean() + (anchors - 0.3).square().mean()
    loss.backward()
    assert model.features[0].weight.grad.abs().sum() > 0
    assert model.geometry.weight.grad.abs().sum() > 0
    assert model.gauge.weight.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_deterministic_cuda_backward_reaches_both_connection_and_gauge_heads():
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        torch.use_deterministic_algorithms(True)
        model = ConnectionRGB(ConnectionRGBConfig(input_edge=128)).cuda()
        geometry, anchors, aspect = model(torch.rand(2, 3, 128, 128, device="cuda"))
        loss = (
            (geometry - 0.2).square().mean()
            + (anchors - 0.4).square().mean()
            + aspect.square().mean()
        )
        loss.backward()
        assert torch.isfinite(model.geometry.weight.grad).all()
        assert model.gauge.weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
