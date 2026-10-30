import numpy as np
import pytest
import torch

from oneshotscan.geometry.spline_bijection import (
    RGBSplineBijection,
    identity_spline_parameters,
    rational_quadratic_spline,
)


def test_identity_spline_including_endpoints_and_unbounded_tails():
    x = torch.linspace(-2, 3, 301, dtype=torch.float64)
    parameters = identity_spline_parameters(x, 8)
    forward, log_derivative = rational_quadratic_spline(x, parameters, bins=8)
    inverse, inverse_log = rational_quadratic_spline(
        forward, parameters, bins=8, inverse=True
    )
    torch.testing.assert_close(forward, x, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(inverse, x, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(log_derivative, torch.zeros_like(x), atol=1e-12, rtol=0)
    torch.testing.assert_close(inverse_log, -log_derivative, atol=1e-12, rtol=0)


@pytest.mark.parametrize("bins", [4, 16, 32])
def test_random_splines_have_analytic_inverse_and_positive_derivatives(bins):
    generator = torch.Generator().manual_seed(418)
    x = torch.linspace(-0.5, 1.5, 257, dtype=torch.float64)
    shared = torch.randn(3 * bins - 1, generator=generator, dtype=x.dtype) * 0.6
    parameters = shared.expand(len(x), -1)
    mapped, forward_log = rational_quadratic_spline(x, parameters, bins=bins)
    recovered, inverse_log = rational_quadratic_spline(
        mapped, parameters, bins=bins, inverse=True
    )
    assert (mapped.diff() > 0).all()
    torch.testing.assert_close(recovered, x, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(inverse_log, -forward_log, atol=1e-8, rtol=1e-8)


def test_spline_gradients_match_finite_difference_and_analytic_jacobian():
    generator = torch.Generator().manual_seed(419)
    values = torch.tensor([0.12, 0.45, 0.78], dtype=torch.float64, requires_grad=True)
    parameters = (
        torch.randn(3, 11, generator=generator, dtype=torch.float64) * 0.2
    ).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda x, p: rational_quadratic_spline(x, p, bins=4)[0],
        (values, parameters),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    mapped, log_derivative = rational_quadratic_spline(values, parameters, bins=4)
    derivative = torch.autograd.grad(mapped.sum(), values, retain_graph=True)[0]
    torch.testing.assert_close(derivative, log_derivative.exp())
    assert torch.autograd.gradcheck(
        lambda x, p: rational_quadratic_spline(x, p, bins=4, inverse=True)[0],
        (values, parameters),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_conditioned_map_roundtrips_and_logdet_matches_full_autograd():
    torch.manual_seed(420)
    model = RGBSplineBijection(
        layers=4, bins=8, context_channels=32, hidden=32
    ).double()
    rgb = torch.rand(1, 3, 64, 64, dtype=torch.float64)
    encoded = model.encode(rgb)
    point = torch.tensor([[[0.31, 0.72]]], dtype=torch.float64, requires_grad=True)
    mapped, logdet = model.transform(point, encoded)
    recovered, inverse_logdet = model.transform(mapped, encoded, inverse=True)
    torch.testing.assert_close(recovered, point, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(inverse_logdet, -logdet, atol=1e-8, rtol=1e-8)
    jacobian = torch.autograd.functional.jacobian(
        lambda p: model.transform(p.reshape(1, 1, 2), encoded)[0].reshape(2),
        point.reshape(2),
    )
    assert torch.linalg.det(jacobian) > 0
    torch.testing.assert_close(torch.linalg.det(jacobian).log(), logdet[0, 0])


def test_model_uses_rgb_and_has_no_frozen_parameter_branch():
    torch.manual_seed(421)
    model = RGBSplineBijection(layers=2, bins=4, context_channels=32, hidden=32)
    rgb = torch.rand(2, 3, 64, 64)
    point = torch.rand(2, 17, 2)
    mapped, ratio, _ = model(rgb, point)
    assert (mapped[0] - mapped[1]).abs().max() > 1e-7
    (mapped.square().mean() + ratio.log().square().mean()).backward()
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert any(
        parameter.grad.abs().sum() > 0 for parameter in model.encoder.parameters()
    )
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_strict_deterministic_forward_inverse_and_parameter_gradients():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(422)
        model = RGBSplineBijection(
            layers=4, bins=8, context_channels=32, hidden=32
        ).cuda()
        rgb = torch.rand(2, 3, 128, 128, device="cuda")
        points = torch.rand(2, 65, 2, device="cuda")
        encoded = model.encode(rgb)
        mapped, logdet = model.transform(points, encoded)
        recovered, inverse_logdet = model.transform(mapped, encoded, inverse=True)
        torch.testing.assert_close(recovered, points, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(inverse_logdet, -logdet, atol=3e-4, rtol=3e-4)
        (mapped.square().mean() + inverse_logdet.square().mean()).backward()
        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("shape", [(1, 3, 60, 64), (1, 1, 64, 64)])
def test_invalid_rgb_layout_is_rejected(shape):
    model = RGBSplineBijection(layers=2, bins=4, context_channels=32, hidden=32)
    with pytest.raises(ValueError):
        model.encode(torch.zeros(shape))
