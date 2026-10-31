"""Spectral-kernel, endpoint interpolation, replay and CUDA checks."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from oneshotscan.geometry.fourier_operator import (
    FourierGeometry,
    FourierGeometryConfig,
    FourierIntegral,
    linear_interpolation_weights,
    load_fourier_geometry,
    save_fourier_geometry,
)


def tiny_config():
    return FourierGeometryConfig(
        input_edge=64,
        patch_size=4,
        width=8,
        modes=4,
        layers=2,
        padding=4,
        grid_hw=(9, 7),
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"input_edge": 0},
        {"input_edge": 65},
        {"patch_size": 0},
        {"width": True},
        {"width": 2},
        {"modes": 0},
        {"modes": 60},
        {"layers": 0},
        {"padding": -1},
        {"grid_hw": (2, 9)},
    ],
)
def test_configuration_rejects_invalid_or_overlapping_spectral_bands(settings):
    with pytest.raises(ValueError):
        FourierGeometryConfig(**settings)


def test_spectral_integral_matches_an_independent_numpy_transform():
    torch.manual_seed(63)
    integral = FourierIntegral(2, 3).double()
    field = torch.randn(1, 2, 10, 12, dtype=torch.float64)
    observed = integral(field).detach().numpy()
    spectrum = np.fft.rfft2(field.numpy(), norm="ortho")
    transformed = np.zeros_like(spectrum)
    weights = integral.kernel.detach().numpy()
    kernel = weights[..., 0] + 1j * weights[..., 1]
    transformed[:, :, :3, :3] = np.einsum(
        "bixy,ioxy->boxy", spectrum[:, :, :3, :3], kernel[0]
    )
    transformed[:, :, -3:, :3] = np.einsum(
        "bixy,ioxy->boxy", spectrum[:, :, -3:, :3], kernel[1]
    )
    expected = np.fft.irfft2(transformed, s=(10, 12), norm="ortho")
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def test_dc_kernel_has_a_global_receptive_field_and_correct_gradient():
    integral = FourierIntegral(1, 1)

    with torch.no_grad():
        integral.kernel.zero_()
        integral.kernel[0, 0, 0, 0, 0, 0] = 1

    field = torch.zeros(1, 1, 16, 16)
    field[0, 0, 14, 13] = 1
    field.requires_grad_(True)
    result = integral(field)
    torch.testing.assert_close(result, torch.full_like(result, 1 / 256))
    result[0, 0, 2, 3].backward()
    torch.testing.assert_close(field.grad, torch.full_like(field, 1 / 256))


def test_dense_endpoint_interpolation_matches_bilinear_values_and_edges():
    field = torch.randn(2, 3, 8, 6, dtype=torch.float64)
    rows = linear_interpolation_weights(8, 11).double()
    columns = linear_interpolation_weights(6, 9).double()
    result = rows @ (field @ columns.T)
    expected = F.interpolate(field, (11, 9), mode="bilinear", align_corners=True)
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rows.sum(dim=1), torch.ones(11, dtype=torch.float64))
    torch.testing.assert_close(result[:, :, 0, 0], field[:, :, 0, 0])
    torch.testing.assert_close(result[:, :, -1, -1], field[:, :, -1, -1])


def test_spectral_input_gradient_matches_finite_differences():
    torch.manual_seed(67)
    integral = FourierIntegral(1, 2).double()
    field = torch.randn(1, 1, 6, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(integral, (field,), eps=1e-6, atol=1e-5)


def test_rgb_geometry_has_complete_grid_image_conditioning_and_spectral_gradients():
    torch.manual_seed(71)
    model = FourierGeometry(tiny_config())
    image = torch.rand(2, 3, 64, 64)
    grid, log_aspect = model(image)
    assert grid.shape == (2, 2, 9, 7)
    assert log_aspect.shape == (2,)
    assert torch.isfinite(grid).all()
    assert (grid[0] - grid[1]).abs().max() > 1e-6
    (grid.square().mean() + log_aspect.square().mean()).backward()

    for block in model.blocks:
        gradient = block.integral.kernel.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().max() > 0

    with pytest.raises(ValueError, match="recorded edge"):
        model(torch.rand(1, 3, 32, 32))


def test_safe_checkpoint_and_torchscript_replay_actual_forward_contract(tmp_path):
    torch.manual_seed(73)
    model = FourierGeometry(tiny_config()).eval()
    first = torch.rand(1, 3, 64, 64)
    second = torch.rand(1, 3, 64, 64)
    checkpoint = tmp_path / "geometry.pt"
    digest = save_fourier_geometry(
        model, checkpoint, {"training_sources": ["doc3d", "uvdoc-raw"]}
    )
    restored, provenance = load_fourier_geometry(checkpoint)
    assert len(digest) == 64
    assert provenance["training_sources"] == ["doc3d", "uvdoc-raw"]

    with torch.no_grad():
        for actual, expected in zip(restored(second), model(second)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        traced = torch.jit.trace(model, first)
        path = tmp_path / "geometry.torchscript.pt"
        traced.save(str(path))
        reloaded = torch.jit.load(str(path))

        for actual, expected in zip(reloaded(second), model(second)):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_loader_rejects_an_unrelated_checkpoint(tmp_path):
    path = tmp_path / "unrelated.pt"
    torch.save({"schema": "unrelated"}, path)

    with pytest.raises(ValueError, match="not an RGB Fourier"):
        load_fourier_geometry(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_strict_deterministic_forward_backward_and_serialization(tmp_path):
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(79)
        model = FourierGeometry(tiny_config()).cuda()
        image = torch.rand(2, 3, 64, 64, device="cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            grid, ratio = model(image)
            loss = grid.square().mean() + ratio.square().mean()
            loss.backward()
            optimizer.step()

        path = tmp_path / "cuda.pt"
        save_fourier_geometry(model, path, {"training_sources": ["doc3d", "uvdoc-raw"]})
        reloaded, _ = load_fourier_geometry(path, "cuda")

        with torch.no_grad():
            for actual, expected in zip(reloaded(image), model(image)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)
