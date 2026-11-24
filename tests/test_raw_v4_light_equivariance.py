import torch

from research.raw_v4_methods.intrinsic_model import MAX_LOG_GAIN, srgb_linear
from research.raw_v4_methods.light_equivariance import (
    attenuation_fields,
    context_view,
    crossed_loss,
    darken,
    differential_loss,
    difference_error,
    material_depth,
    material_view,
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


def test_exterior_views_leave_the_page_and_collar_bit_identical():
    image = torch.full((1, 3, 24, 24), 0.63)
    paper = torch.zeros_like(image[:, :1])
    paper[:, :, 8:16, 8:16] = 1
    depth = torch.full_like(paper, 0.8)

    exterior, expected = context_view(image, paper, depth, exterior_only=True)
    shared, shared_depth = context_view(image, paper, depth, exterior_only=False)

    assert torch.equal(exterior[:, :, 6:18, 6:18], image[:, :, 6:18, 6:18])
    assert torch.equal(exterior[:, :, :6], shared[:, :, :6])
    assert (shared < image).all()
    assert torch.equal(shared_depth, depth)
    assert not expected.any()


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


def test_printing_changes_only_interior_reflectance_not_known_light():
    def draw():
        return material_depth(paper, generator=torch.Generator().manual_seed(419))

    paper = torch.zeros((8, 1, 45, 51), dtype=torch.bool)
    paper[..., 6:-6, 6:-6] = True
    depth = draw()
    torch.testing.assert_close(depth, draw(), rtol=0, atol=0)
    assert depth.shape == (8, 3, 45, 51)
    assert depth.max() > 0.35
    assert not depth[..., :9, :].any()

    target = torch.full_like(depth, 0.78)
    light = torch.linspace(0.0, 0.72, paper.shape[-1])[None, None, None, :]
    input_rgb = darken(target, light)
    modified = material_view(input_rgb, depth)
    modified_target = material_view(target, depth)
    assert torch.equal(modified[depth == 0], input_rgb[depth == 0])
    torch.testing.assert_close(modified, darken(modified_target, light))


def test_crossed_loss_rejects_erasing_ink_or_ignoring_added_light():
    photo = torch.full((1, 3, 12, 12), 0.45)
    light = torch.zeros_like(photo[:, :1])
    light[..., 2:4, :] = 0.4
    material = torch.zeros_like(photo)
    material[..., :, 3:6] = 0.5
    support = torch.ones_like(light)
    printed = torch.full_like(photo, 0.2, requires_grad=True)
    relit = (printed.detach() + light).requires_grad_()

    def evaluate(both):
        return crossed_loss(printed, relit, both, light, material, photo, support)

    assert evaluate(relit) == 0
    missed = printed.detach().clone().requires_grad_()
    assert evaluate(missed) > 0.3
    assert evaluate(relit.detach() + material) > 0.4
    evaluate(missed).backward()
    assert printed.grad is None and relit.grad is None
    assert missed.grad.abs().sum() > 0
