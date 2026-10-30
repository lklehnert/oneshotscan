import pytest
import torch
from torch.nn import functional as F

from oneshotscan.geometry.selective_scan import (
    StateGeometry,
    StateGeometryConfig,
    affine_prefix,
    merge_routes,
    raster_routes,
    resize_field,
)


def serial_prefix(decay, increment):
    state = torch.zeros_like(increment[:, 0])
    states = []

    for index in range(increment.shape[1]):
        state = decay[:, index] * state + increment[:, index]
        states.append(state)

    return torch.stack(states, dim=1)


@pytest.mark.parametrize("length", [1, 2, 3, 17, 80, 6400])
def test_parallel_recurrence_matches_serial(length):
    generator = torch.Generator().manual_seed(6143)
    decay = torch.rand(2, length, 3, generator=generator, dtype=torch.float64)
    increment = torch.randn(2, length, 3, generator=generator, dtype=torch.float64)
    _, actual = affine_prefix(decay, increment)
    torch.testing.assert_close(actual, serial_prefix(decay, increment))


def test_recurrence_gradients_match_serial():
    decay = torch.rand(2, 17, 3, dtype=torch.float64, requires_grad=True)
    increment = torch.randn(2, 17, 3, dtype=torch.float64, requires_grad=True)
    _, actual = affine_prefix(decay, increment)
    expected = serial_prefix(decay, increment)
    actual_gradients = torch.autograd.grad(actual.square().sum(), (decay, increment))
    expected_gradients = torch.autograd.grad(
        expected.square().sum(), (decay, increment)
    )

    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)


def test_recurrence_gradcheck():
    decay = torch.rand(1, 5, 2, dtype=torch.float64, requires_grad=True)
    increment = torch.randn(1, 5, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: affine_prefix(a, b)[1], (decay, increment)
    )


@pytest.mark.parametrize("decay", [0.0, 1e-30, 0.999999, 1.0])
def test_long_recurrence_remains_finite(decay):
    values = torch.ones(1, 6400, 2)
    _, state = affine_prefix(values * decay, values)
    assert torch.isfinite(state).all()
    torch.testing.assert_close(
        state, serial_prefix(values * decay, values), rtol=1e-4, atol=1e-3
    )


def test_four_raster_routes_roundtrip():
    field = torch.randn(2, 5, 7, 3, dtype=torch.float64)
    torch.testing.assert_close(merge_routes(raster_routes(field), 5, 7), field)


def test_matrix_resize_matches_corner_aligned_interpolation():
    field = torch.randn(2, 2, 11, 7, dtype=torch.float64, requires_grad=True)
    actual = resize_field(field, (17, 13))
    expected = F.interpolate(field, size=(17, 13), mode="bilinear", align_corners=True)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert torch.isfinite(field.grad).all()


def test_complete_grid_and_nonzero_encoder_gradients_after_initial_head_step():
    model = StateGeometry(StateGeometryConfig(width=8, depth=2, grid_hw=(17, 13)))
    image = torch.rand(2, 3, 32, 32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for _ in range(2):
        output = model(image)
        loss = (output["grid"] - 0.1).square().mean()
        loss = loss + (output["log_aspect"] - 0.2).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    assert output["grid"].shape == (2, 2, 17, 13)
    assert output["log_aspect"].shape == (2,)
    assert torch.isfinite(model.stem.weight.grad).all()
    assert model.stem.weight.grad.abs().sum() > 0
    assert model.blocks[0].log_rate.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_strict_cuda_backward():
    original = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = StateGeometry(StateGeometryConfig(width=8, depth=2)).cuda()
        image = torch.rand(2, 3, 64, 64, device="cuda")
        output = model(image)
        (
            output["grid"].square().mean() + output["log_aspect"].square().mean()
        ).backward()
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
    finally:
        torch.use_deterministic_algorithms(original)
