"""Change-of-variables identities, likelihood gradients and checkpoint replay."""

import math

import pytest
import torch

from oneshotscan.geometry.flat_patch_density import (
    AffineCoupling,
    DensityConfig,
    FlatPatchDensity,
)


def test_affine_coupling_inverse_and_exact_log_determinant():
    torch.manual_seed(82)
    coupling = AffineCoupling(8, 8, 0, 0.8).double()

    with torch.no_grad():
        coupling.conditioner[-1].weight.normal_(0, 0.02)
        coupling.conditioner[-1].bias.normal_(0, 0.02)

    values = torch.randn(1, 1, 8, 8, dtype=torch.float64)
    encoded, log_jacobian = coupling(values)
    restored = coupling.inverse(encoded)
    torch.testing.assert_close(restored, values, atol=1e-12, rtol=1e-12)
    jacobian = torch.autograd.functional.jacobian(
        lambda flat: coupling(flat.reshape(1, 1, 8, 8))[0].flatten(),
        values.flatten(),
    )
    sign, logdet = torch.linalg.slogdet(jacobian)
    assert sign == 1
    torch.testing.assert_close(logdet, log_jacobian[0], atol=1e-10, rtol=1e-10)


def test_initial_density_includes_bounded_logit_jacobian():
    model = FlatPatchDensity(DensityConfig(side=8, width=8, layers=2)).double()
    pixels = torch.linspace(0, 1, 64, dtype=torch.float64).reshape(1, 1, 8, 8)
    bounded = 0.05 + 0.9 * pixels
    logits = bounded.log() - torch.log1p(-bounded)
    expected = (
        -0.5 * (logits.square() + math.log(2 * math.pi))
        + math.log(0.9)
        - bounded.log()
        - torch.log1p(-bounded)
    ).sum()
    torch.testing.assert_close(model(pixels)[0], expected, atol=1e-11, rtol=1e-11)


def test_trained_likelihood_has_finite_pixel_and_parameter_gradients():
    torch.manual_seed(39)
    model = FlatPatchDensity(DensityConfig(side=8, width=8, layers=4))
    pixels = torch.rand(3, 1, 8, 8, requires_grad=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        (-model(pixels).mean()).backward()
        optimizer.step()

    assert pixels.grad.abs().sum() > 0
    assert torch.isfinite(pixels.grad).all()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert model.couplings[0].conditioner[0].weight.grad.abs().sum() > 0


def test_checkpoint_preserves_scores_and_training_only_receipt(tmp_path):
    torch.manual_seed(183)
    model = FlatPatchDensity(DensityConfig(side=8, width=8, layers=2))
    pixels = torch.rand(2, 1, 8, 8)
    path = tmp_path / "density.pt"
    receipt = {"scope": "positive-only training; no scanner accuracy", "step": 7}
    model.save(path, receipt=receipt)
    restored, observed = FlatPatchDensity.load(path)
    assert observed == receipt
    torch.testing.assert_close(restored(pixels), model(pixels), atol=0, rtol=0)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan")])
def test_out_of_domain_pixels_are_rejected(value):
    model = FlatPatchDensity(DensityConfig(side=8, width=8, layers=2))

    with pytest.raises(ValueError, match="finite and within"):
        model(torch.full((1, 1, 8, 8), value))


def test_patch_shape_and_invalid_configurations_are_rejected():
    with pytest.raises(ValueError, match="dimensions"):
        DensityConfig(side=9)

    with pytest.raises(ValueError, match="margin"):
        DensityConfig(logit_margin=0.6)

    with pytest.raises(ValueError, match="shape"):
        FlatPatchDensity()(torch.zeros(1, 3, 24, 24))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_density_is_deterministic_and_has_pixel_gradients():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    results = []

    try:
        for _ in range(2):
            torch.manual_seed(93)
            model = FlatPatchDensity(DensityConfig(side=8, width=8, layers=2)).cuda()
            pixels = torch.rand(4, 1, 8, 8, device="cuda", requires_grad=True)
            (-model(pixels).mean()).backward()
            results.append(pixels.grad.detach().clone())

        assert torch.isfinite(results[0]).all()
        assert results[0].abs().sum() > 0
        torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
    finally:
        torch.use_deterministic_algorithms(previous)
