import torch

from research.raw_v4_methods.intrinsic_model import MAX_LOG_GAIN, srgb_linear
from research.raw_v4_methods.light_equivariance import (
    attenuation_fields,
    darken,
    differential_loss,
    difference_error,
)


def test_relighting_is_linear_and_repeatable():
    def draw():
        return attenuation_fields(
            12, 64, generator=torch.Generator().manual_seed(907), device="cpu"
        )

    depth = draw()
    assert depth.shape == (12, 1, 64, 64)
    torch.testing.assert_close(depth, draw(), rtol=0, atol=0)
    assert torch.count_nonzero(depth < 0.01) > 0
    assert 0.4 < depth.max() < MAX_LOG_GAIN

    values = torch.tensor([0.04, 0.38, 0.85])[None, :, None, None]
    image = torch.ones((12, 3, 64, 64)) * values
    relit = darken(image, depth)
    torch.testing.assert_close(
        srgb_linear(relit), srgb_linear(image) * depth.neg().exp()
    )
    torch.testing.assert_close(darken(image, torch.zeros_like(depth)), image)


def test_equivariance_is_gated_and_respects_gain_cap():
    image = torch.full((1, 3, 8, 8), 0.5)
    base = torch.full_like(image, 0.3, requires_grad=True)
    depth = torch.full((1, 1, 8, 8), 0.6)
    depth[..., :4] = MAX_LOG_GAIN
    correct = (base.detach() + depth).clamp(max=MAX_LOG_GAIN)
    assert not difference_error(base, correct, depth).any()

    support = torch.ones_like(depth)
    support[..., 4:] = 0
    changed = torch.zeros_like(image, requires_grad=True)
    loss = differential_loss(base, changed, depth, image, support)
    loss.backward()
    assert base.grad is None
    assert changed.grad[..., :4].abs().min() > 0
    assert not changed.grad[..., 4:].any()
    assert not differential_loss(base, changed, depth, torch.zeros_like(image), support)
