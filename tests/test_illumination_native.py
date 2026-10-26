from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from oneshotscan.lighting.illumination_native import (
    NativeShadowConfig,
    NativeShadowUNet,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_model,
)
from oneshotscan.lighting.illumination_shadow import shadow_field_loss


def config():
    return NativeShadowConfig(
        channels=4,
        detail_channels=4,
        refiner_channels=4,
        correction_space="encoded",
        max_gain=8,
    )


def inputs(device="cpu"):
    image = torch.full((1, 3, 48, 56), 0.3, device=device)
    return (
        image,
        torch.full_like(image, 0.25),
        torch.ones((1, 1, 48, 56), device=device),
    )


def test_zero_native_refiner_preserves_parent_and_freezes_every_parent_weight():
    model = NativeShadowUNet(config()).train()
    image, prior, support = inputs()
    field = model(image, prior, support)

    torch.testing.assert_close(
        field, model.parent(image, prior, support), rtol=0, atol=0
    )
    assert not model.parent.training
    assert all(not parameter.requires_grad for parameter in model.parent.parameters())
    assert (
        sum(parameter.numel() for parameter in NativeShadowUNet().parameters())
        < 1_000_000
    )
    assert field.shape == image.shape

    with pytest.raises(ValueError, match="multiples of eight"):
        model(image[..., :-1], prior[..., :-1], support[..., :-1])

    with pytest.raises(ValueError, match="refiner width"):
        replace(config(), refiner_channels=3)


def test_local_color_envelopes_keep_a_shadow_step_but_fill_small_dark_strokes():
    image = torch.full((1, 3, 48, 56), 0.7)
    image[:, :, 24:] = 0.3
    image[:, :, 10:12, 10:12] = 0.05
    original = image.clone()
    envelopes = NativeShadowUNet.local_envelopes(image)

    assert envelopes.shape == (1, 9, 48, 56)
    torch.testing.assert_close(envelopes[:, :3, 11, 11], torch.full((1, 3), 0.7))
    torch.testing.assert_close(envelopes[:, :, 35, 25], torch.full((1, 9), 0.3))
    torch.testing.assert_close(image, original)


def backward(device):
    model = NativeShadowUNet(config()).to(device)

    with torch.no_grad():
        # A width-four numerical fixture can otherwise initialize every final
        # ReLU channel inactive. Keep this gradient-path fixture nondegenerate.
        model.decoder[-1][2].bias.fill_(0.5)

    image, prior, support = inputs(device)
    valid = torch.ones((1, 48, 56), dtype=torch.bool, device=device)
    target = torch.full_like(image, 0.8)
    loss, _ = shadow_field_loss(
        model(image, prior, support), image, target, valid, valid, valid, model.config
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(model.head.weight.grad).all()
    assert model.head.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.parent.parameters())


def test_native_refiner_receives_gradients_and_parent_does_not():
    backward("cpu")


def test_native_checkpoint_has_separate_schema_and_strict_state(tmp_path):
    model = NativeShadowUNet(config()).eval()
    path = tmp_path / "native.pt"
    save_native_checkpoint(path, model, {"training_sources": ["uvdoc-raw"]})
    recovered, metadata = load_native_checkpoint(path)
    image, prior, support = inputs()

    torch.testing.assert_close(
        recovered(image, prior, support), model(image, prior, support)
    )
    assert metadata["training_sources"] == ["uvdoc-raw"]
    assert not path.with_suffix(".tmp").exists()
    torch.save({"schema": "other"}, path)

    with pytest.raises(ValueError, match="native-detail"):
        load_native_checkpoint(path)


def test_native_training_rejects_invalid_budget_before_files(tmp_path):
    destination = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="positive"):
        train_native_model("absent", "absent", destination, steps=0)

    assert not destination.exists()


def test_actual_cuda_native_backward_is_deterministic():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        backward("cuda")
    finally:
        torch.use_deterministic_algorithms(previous)
