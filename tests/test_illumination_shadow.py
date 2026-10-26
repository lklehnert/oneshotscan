from dataclasses import replace

import numpy as np
import pytest
import torch

from oneshotscan.lighting.illumination_model import (
    IlluminationUNet,
    LightingModelConfig,
    to_linear,
)
from oneshotscan.lighting.illumination_shadow import (
    ShadowFieldConfig,
    ShadowFieldUNet,
    corrected_shadow_pixels,
    load_shadow_checkpoint,
    save_shadow_checkpoint,
    shadow_field_loss,
)


def small_config(**kwargs):
    return ShadowFieldConfig(channels=4, detail_channels=4, **kwargs)


@pytest.mark.parametrize("space", ["linear", "encoded"])
def test_known_lighting_field_preserves_texture_exactly_and_has_zero_loss(space):
    config = small_config(correction_space=space)
    image = torch.full((1, 3, 16, 24), 0.3)
    target = torch.full_like(image, 0.75)
    observed = image if space == "encoded" else to_linear(image)
    reference = target if space == "encoded" else to_linear(target)
    white = 0.97 if space == "encoded" else ((0.97 + 0.055) / 1.055) ** 2.4
    field = (white * observed / reference).requires_grad_()
    valid = torch.ones((1, 16, 24), dtype=torch.bool)
    paper = torch.zeros_like(valid)
    corrected, gain = corrected_shadow_pixels(image, field, config)
    loss, components = shadow_field_loss(
        field, image, target, valid, paper, valid, config
    )
    loss.backward()

    torch.testing.assert_close(corrected, target, atol=1e-6, rtol=1e-6)
    assert loss < 1e-6 and torch.isfinite(field.grad).all()
    assert gain.min() > 0 and gain.max() <= config.max_gain
    assert all(np.isfinite(value) for value in components.values())


def test_zero_confidence_does_not_prevent_learned_shadow_repair():
    model = ShadowFieldUNet(small_config()).eval()
    image = torch.full((1, 3, 40, 56), 0.3)
    prior = torch.full_like(image, 0.2)
    support = torch.zeros((1, 1, 40, 56))

    with torch.no_grad():
        model.coarse.head.bias.fill_(0.2)
        field = model(image, prior, support)

    assert field.shape == image.shape
    assert field.min() > prior.max()
    assert field.min() >= model.config.minimum_field and field.max() <= 1

    with pytest.raises(ValueError, match="same-size prior"):
        model(image, prior[..., :-1], support)


def test_two_scale_checkpoint_is_separate_and_old_backbone_state_loads_strictly(
    tmp_path,
):
    config = small_config()
    model = ShadowFieldUNet(config).eval()
    old = IlluminationUNet(
        LightingModelConfig(channels=4, architecture="residual-envelope")
    )
    model.coarse.load_state_dict(old.state_dict(), strict=True)
    path = tmp_path / "shadow.pt"
    save_shadow_checkpoint(path, model, {"training_sources": ["uvdoc-raw"]})
    recovered, metadata = load_shadow_checkpoint(path)
    image = torch.rand((1, 3, 40, 56))
    prior, support = torch.full_like(image, 0.5), torch.ones((1, 1, 40, 56))

    torch.testing.assert_close(
        recovered(image, prior, support), model(image, prior, support)
    )
    assert metadata["training_sources"] == ["uvdoc-raw"]
    assert (
        sum(parameter.numel() for parameter in ShadowFieldUNet().parameters())
        < 1_000_000
    )

    torch.save({"schema": "old-or-unknown"}, path)

    with pytest.raises(ValueError, match="two-scale"):
        load_shadow_checkpoint(path)


def test_black_pixels_and_missing_masks_have_finite_backward():
    model = ShadowFieldUNet(small_config())
    image = torch.zeros((1, 3, 32, 40))
    prior, support = torch.ones_like(image), torch.zeros((1, 1, 32, 40))
    field = model(image, prior, support)
    valid = torch.zeros((1, 32, 40), dtype=torch.bool)
    loss, _ = shadow_field_loss(field, image, image, valid, valid, valid, model.config)
    loss.backward()

    assert loss == 0
    assert torch.isfinite(model.detail_head.weight.grad).all()

    with pytest.raises(ValueError, match="BHW masks"):
        shadow_field_loss(
            field, image, image, valid[:, None], valid, valid, model.config
        )

    with pytest.raises(ValueError, match="Correction space"):
        replace(model.config, correction_space="unknown")


def test_shadow_detail_and_coarse_gradients_are_deterministic_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = ShadowFieldUNet(small_config()).cuda()
        image = torch.full((1, 3, 48, 56), 0.3, device="cuda")
        target = torch.full_like(image, 0.8)
        prior = torch.full_like(image, 0.3)
        support = torch.ones((1, 1, 48, 56), device="cuda")
        valid = torch.ones((1, 48, 56), dtype=torch.bool, device="cuda")
        loss, _ = shadow_field_loss(
            model(image, prior, support),
            image,
            target,
            valid,
            valid,
            valid,
            model.config,
        )
        loss.backward()

        assert torch.isfinite(model.detail_head.weight.grad).all()
        assert model.detail_head.weight.grad.abs().sum() > 0
        assert model.coarse.head.weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
