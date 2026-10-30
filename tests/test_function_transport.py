"""Function values must remain independent predictions with checkable algebra."""

import math

import pytest
import torch

from oneshotscan.geometry.function_transport import (
    DeterministicAreaPool2d,
    FunctionTransportConfig,
    FunctionTransportNet,
    algebra_residuals,
    function_transport_loss,
    material_grid,
    recover_coordinates,
    source_function_jacobian,
    source_functions,
)


def test_pullback_preserves_products_and_source_positions():
    xy = 0.7 * material_grid((17, 13), dtype=torch.float64) + 0.08
    values = source_functions(xy)
    torch.testing.assert_close(
        algebra_residuals(values),
        torch.zeros_like(algebra_residuals(values)),
        atol=1e-12,
        rtol=0,
    )
    torch.testing.assert_close(recover_coordinates(values), xy, atol=1e-12, rtol=0)


def test_soft_transport_mixture_violates_multiplicativity():
    first = 0.7 * material_grid((7, 9), dtype=torch.float64)
    second = first + 0.2
    mixture = (source_functions(first) + source_functions(second)) / 2
    variance = mixture[:, 3] - mixture[:, 1].square()
    expected = 0.25 * (first[:, 0] - second[:, 0]).square()
    torch.testing.assert_close(variance, expected)
    assert algebra_residuals(mixture).square().mean() > 0


def test_probe_jacobian_matches_autograd():
    xy = torch.tensor([[[[0.13]], [[-0.21]]]], dtype=torch.float64, requires_grad=True)
    dx, dy = source_function_jacobian(xy)

    for column in range(14):
        gradient = torch.autograd.grad(
            source_functions(xy)[:, column].sum(), xy, retain_graph=True
        )[0]
        torch.testing.assert_close(gradient[:, 0], dx[:, column])
        torch.testing.assert_close(gradient[:, 1], dy[:, column])


def test_noncoordinate_columns_affect_recovered_map():
    xy = material_grid((9, 7), dtype=torch.float64) * 0.5
    probes = source_functions(xy)
    changed = probes.clone()
    changed[:, 6] += 0.05
    torch.testing.assert_close(changed[:, 1:3], probes[:, 1:3])
    assert (recover_coordinates(changed) - xy).abs().max() > 1e-4


def test_operator_columns_are_independent_network_outputs():
    model = FunctionTransportNet(
        FunctionTransportConfig((9, 7), channels=16, latent_width=24)
    )
    image = torch.rand(2, 3, 64, 64)
    first = model(image)["operator"].detach().clone()

    with torch.no_grad():
        bias = model.head[-1].bias.reshape(13, 9, 7)
        bias[2] += 0.2

    second = model(image)["operator"]
    torch.testing.assert_close(second[:, 1:3], first[:, 1:3])
    torch.testing.assert_close(
        second[:, 3] - first[:, 3], torch.full_like(second[:, 3], 0.2)
    )
    assert algebra_residuals(second).square().mean() > 0


@pytest.mark.parametrize("coordinate_control", [False, True])
def test_supervision_has_finite_nonzero_rgb_network_gradients(coordinate_control):
    config = FunctionTransportConfig(
        (9, 7), channels=16, latent_width=24, coordinate_control=coordinate_control
    )
    model = FunctionTransportNet(config)
    prediction = model(torch.rand(2, 3, 64, 64))
    target = material_grid(config.material_hw).expand(2, -1, -1, -1) * 0.6 + 0.1
    loss, terms = function_transport_loss(
        prediction, target, torch.full((2,), math.log(0.7))
    )
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(
        gradient is not None and torch.isfinite(gradient).all()
        for gradient in gradients
    )
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert all(value.isfinite() for value in terms.values())


@pytest.mark.parametrize("shape", [(1, 2, 4, 4), (1, 13, 4, 4)])
def test_recovery_requires_complete_probe_columns(shape):
    with pytest.raises(ValueError, match="source-function"):
        recover_coordinates(torch.zeros(shape))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_function_projection_and_backward():
    model = FunctionTransportNet(
        FunctionTransportConfig((9, 7), channels=16, latent_width=24)
    ).cuda()
    prediction = model(torch.rand(2, 3, 64, 64, device="cuda"))
    target = material_grid((9, 7), device="cuda").expand(2, -1, -1, -1) * 0.8
    loss, _ = function_transport_loss(prediction, target, torch.zeros(2, device="cuda"))
    loss.backward()
    recovered = recover_coordinates(prediction["operator"].detach())
    assert recovered.shape == (2, 2, 9, 7)
    assert recovered.isfinite().all()


@pytest.mark.parametrize("input_hw", [(24, 24), (23, 19), (4, 4)])
def test_bin_means_match_adaptive_pool_values_and_cpu_gradients(input_hw):
    features = torch.rand(2, 8, *input_hw, dtype=torch.float64, requires_grad=True)
    expected = torch.nn.functional.adaptive_avg_pool2d(features, (4, 4))
    actual = DeterministicAreaPool2d((4, 4))(features)
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual.square().sum(), features)[0]
    expected_gradient = torch.autograd.grad(expected.square().sum(), features)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("coordinate_control", [False, True])
def test_real_input_shape_trains_under_strict_cuda_determinism(coordinate_control):
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        config = FunctionTransportConfig(
            (9, 7), channels=16, latent_width=24, coordinate_control=coordinate_control
        )
        model = FunctionTransportNet(config).cuda()
        prediction = model(torch.rand(2, 3, 384, 384, device="cuda"))
        target = (
            material_grid(config.material_hw, device="cuda").expand(2, -1, -1, -1) * 0.7
        )
        loss, _ = function_transport_loss(
            prediction, target, torch.zeros(2, device="cuda")
        )
        loss.backward()
        assert model.encoder[0].weight.grad.isfinite().all()
    finally:
        torch.use_deterministic_algorithms(previous)
