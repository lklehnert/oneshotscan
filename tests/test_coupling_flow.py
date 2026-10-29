import pytest
import torch

from oneshotscan.geometry.coupling_flow import AffineCouplingFlow, CouplingFlowConfig


def fixture_parameters(*, batch=2, layers=6, knots=9):
    generator = torch.Generator().manual_seed(1739)
    config = CouplingFlowConfig(layers=layers, knots=knots)
    coefficients = 0.4 * torch.randn(
        batch, *config.parameter_shape, generator=generator, dtype=torch.float64
    )
    queries = (
        2.5 * torch.rand(batch, 23, 2, generator=generator, dtype=torch.float64) - 0.75
    )
    return AffineCouplingFlow(config), coefficients, queries


def test_zero_coefficients_preserve_every_coordinate():
    flow, coefficients, queries = fixture_parameters()
    mapped, logdet = flow(torch.zeros_like(coefficients), queries, return_logdet=True)

    torch.testing.assert_close(mapped, queries, atol=3e-16, rtol=0)
    torch.testing.assert_close(logdet, torch.zeros_like(logdet), atol=0, rtol=0)


@pytest.mark.parametrize("layers", [2, 7, 24])
def test_forward_inverse_round_trip_including_outside_control_domain(layers):
    flow, coefficients, queries = fixture_parameters(layers=layers)
    mapped, logdet = flow(coefficients, queries, return_logdet=True)
    recovered, inverse_logdet = flow(
        coefficients, mapped, inverse=True, return_logdet=True
    )

    torch.testing.assert_close(recovered, queries, atol=2e-13, rtol=2e-13)
    torch.testing.assert_close(
        logdet + inverse_logdet, torch.zeros_like(logdet), atol=2e-12, rtol=0
    )


def test_analytic_jacobian_matches_autograd_and_has_positive_orientation():
    flow, coefficients, queries = fixture_parameters(batch=1)
    point = queries[:, :1].clone().requires_grad_()
    _, logdet = flow(coefficients, point, return_logdet=True)
    jacobian = torch.autograd.functional.jacobian(
        lambda value: flow(coefficients, value).reshape(2), point
    ).reshape(2, 2)
    determinant = torch.linalg.det(jacobian)

    assert determinant > 0
    torch.testing.assert_close(determinant.log(), logdet[0, 0], atol=1e-12, rtol=1e-12)


def test_constant_coefficients_match_explicit_axis_transforms():
    config = CouplingFlowConfig(layers=2, knots=5)
    flow = AffineCouplingFlow(config)
    coefficients = torch.zeros(1, *config.parameter_shape, dtype=torch.float64)
    coefficients[:, 0, 0] = 0.7
    coefficients[:, 0, 1] = -0.3
    coefficients[:, 1, 0] = -0.4
    coefficients[:, 1, 1] = 0.2
    queries = torch.tensor([[[0.0, 1.0], [0.31, 0.67]]], dtype=torch.float64)
    expected = queries.clone()

    for axis in (0, 1):
        scale = torch.exp(coefficients[0, axis, 0, 0].tanh() * config.log_scale_limit)
        translation = coefficients[0, axis, 1, 0].tanh() * config.translation_limit
        expected[..., axis] = (queries[..., axis] - 0.5) * scale + translation + 0.5

    torch.testing.assert_close(flow(coefficients, queries), expected)


def test_queries_can_broadcast_across_independent_parameter_batches():
    flow, coefficients, queries = fixture_parameters()
    broadcast = flow(coefficients, queries[:1])

    for index in range(len(coefficients)):
        expected = flow(coefficients[index : index + 1], queries[:1])
        torch.testing.assert_close(broadcast[index : index + 1], expected)


def test_parameter_and_query_gradients_match_finite_differences():
    flow, coefficients, queries = fixture_parameters(batch=1, layers=2, knots=4)
    coefficients = coefficients.requires_grad_()
    queries = queries[:, :2].requires_grad_()

    assert torch.autograd.gradcheck(
        lambda parameters, points: flow(parameters, points, return_logdet=True),
        (coefficients, queries),
    )


@pytest.mark.parametrize(
    "replacement",
    [
        {"layers": True},
        {"layers": 1},
        {"knots": 2},
        {"domain_minimum": 1.5},
        {"domain_maximum": float("nan")},
        {"translation_limit": 0},
        {"log_scale_limit": float("inf")},
    ],
)
def test_invalid_configuration_is_rejected(replacement):
    with pytest.raises(ValueError):
        CouplingFlowConfig(**replacement)


@pytest.mark.parametrize("problem", ["parameters", "queries", "batch", "dtype"])
def test_incompatible_tensor_arguments_are_rejected(problem):
    flow, coefficients, queries = fixture_parameters()

    if problem == "parameters":
        coefficients = coefficients[:, :-1]
    elif problem == "queries":
        queries = queries[..., :1]
    elif problem == "batch":
        queries = queries[:1].expand(3, -1, -1)
    else:
        queries = queries.float()

    with pytest.raises(ValueError):
        flow(coefficients, queries)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_values_gradients_and_inverse_match_cpu():
    flow, coefficients, queries = fixture_parameters(batch=1, layers=8)
    coefficients = coefficients.requires_grad_()
    queries = queries.requires_grad_()
    expected = flow(coefficients, queries)
    expected.square().sum().backward()
    cuda_coefficients = coefficients.detach().cuda().requires_grad_()
    cuda_queries = queries.detach().cuda().requires_grad_()
    actual = flow.cuda()(cuda_coefficients, cuda_queries)
    actual.square().sum().backward()

    torch.testing.assert_close(actual.cpu(), expected, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        cuda_coefficients.grad.cpu(), coefficients.grad, atol=2e-11, rtol=2e-11
    )
    torch.testing.assert_close(
        cuda_queries.grad.cpu(), queries.grad, atol=2e-11, rtol=2e-11
    )
    recovered = flow(cuda_coefficients, actual.detach(), inverse=True)
    torch.testing.assert_close(recovered.cpu(), queries, atol=2e-12, rtol=2e-12)
