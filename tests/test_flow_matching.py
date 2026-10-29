"""Path, sampling, feature-coordinate and gradient controls for geometry flow."""

import pytest
import torch

from oneshotscan.geometry.flow_matching import (
    GeometryFlow,
    conditional_path,
    geometry_noise,
    matching_loss,
    normalized_source_xy,
    sample_geometry,
    sample_photo_features,
    source_pixel_xy,
)


def test_straight_path_endpoints_and_velocity():
    generator = torch.Generator().manual_seed(751)
    target = torch.randn((3, 2, 9, 7), generator=generator)
    target_aspect = torch.tensor([-0.4, 0.2, 0.7])
    noise = torch.randn(target.shape, generator=generator)
    noise_aspect = torch.randn((3,), generator=generator)
    time = torch.tensor([0.0, 0.35, 1.0])
    state, aspect, velocity, aspect_velocity = conditional_path(
        target, target_aspect, noise, noise_aspect, time
    )
    torch.testing.assert_close(state[0], noise[0])
    torch.testing.assert_close(state[-1], target[-1])
    torch.testing.assert_close(aspect[0], noise_aspect[0])
    torch.testing.assert_close(aspect[-1], target_aspect[-1])
    torch.testing.assert_close(velocity, target - noise)
    torch.testing.assert_close(aspect_velocity, target_aspect - noise_aspect)
    torch.testing.assert_close(state[1], noise[1] * 0.65 + target[1] * 0.35)


@pytest.mark.parametrize("time", [-0.1, 1.1, float("nan")])
def test_invalid_times_are_rejected(time):
    target = torch.zeros(1, 2, 5, 3)

    with pytest.raises(ValueError, match="Flow states"):
        conditional_path(
            target, torch.zeros(1), target, torch.zeros(1), torch.tensor([time])
        )


def test_source_normalization_is_pixel_center_exact():
    points = torch.tensor(
        [[0.0, 0], [1080.5, 731.75], [1919, 1079]], dtype=torch.float64
    )
    normalized = normalized_source_xy(points, (1080, 1920))
    recovered = source_pixel_xy(normalized, (1080, 1920))
    torch.testing.assert_close(recovered, points)
    torch.testing.assert_close(
        normalized[0], torch.tensor([-1 + 1 / 1920, -1 + 1 / 1080], dtype=torch.float64)
    )


def test_strided_feature_sampling_uses_actual_convolution_centers():
    image_hw = (65, 49)
    y, x = torch.meshgrid(torch.arange(9) * 8.0, torch.arange(7) * 8.0, indexing="ij")
    features = (x + 2 * y)[None, None]
    pixels = torch.tensor([[[[0.5, 2.5], [16.4, 20.1], [47.9, 63.8]]]])
    normalized = normalized_source_xy(pixels, image_hw).permute(0, 3, 1, 2)
    sampled = sample_photo_features(features, normalized, image_hw)
    expected = (pixels[..., 0] + 2 * pixels[..., 1])[:, None]
    torch.testing.assert_close(sampled, expected, atol=2e-5, rtol=1e-6)


def test_noise_is_reproducible_and_contains_fine_variation():
    arguments = {"device": "cpu", "dtype": torch.float32}
    first = geometry_noise(
        2, (17, 13), generator=torch.Generator().manual_seed(481), **arguments
    )
    second = geometry_noise(
        2, (17, 13), generator=torch.Generator().manual_seed(481), **arguments
    )
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    assert first[0].shape == (2, 2, 17, 13)
    assert torch.diff(first[0], n=3, dim=-1).std() > 0.1


def test_from_scratch_vector_field_shapes_and_gradients():
    torch.manual_seed(977)
    model = GeometryFlow(width=16, embedding=32, condition_channels=16)
    torch.nn.init.normal_(model.velocity_xy.weight, std=0.02)
    torch.nn.init.normal_(model.velocity_aspect[-1].weight, std=0.02)
    photo = torch.rand(2, 3, 64, 80)
    state = torch.randn(2, 2, 19, 13)
    aspect = torch.tensor([-0.3, 0.4])
    time = torch.tensor([0.2, 0.8])
    velocity, aspect_velocity = model(photo, state, aspect, time)
    assert velocity.shape == state.shape
    assert aspect_velocity.shape == aspect.shape
    loss, metrics = matching_loss(
        velocity, aspect_velocity, torch.zeros_like(state), torch.zeros_like(aspect)
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert set(metrics) == {"map_velocity_mse", "aspect_velocity_mse"}
    assert model.photo_encoder[0].weight.grad.abs().sum() > 0
    assert model.velocity_xy.weight.grad.abs().sum() > 0
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_heun_integrates_known_time_dependent_field():
    class KnownField:
        def encode_photo(self, photo):
            return photo

        def velocity(self, features, image_hw, xy, aspect, time):
            spatial = (2 * time)[:, None, None, None].expand_as(xy)
            return spatial, -2 * time

    photo = torch.zeros(2, 3, 32, 40)
    generator = torch.Generator().manual_seed(1741)
    original_xy, original_aspect = geometry_noise(
        2, (9, 7), device="cpu", dtype=photo.dtype, generator=generator
    )
    xy, aspect = sample_geometry(
        KnownField(), photo, grid_hw=(9, 7), steps=5, seed=1741
    )
    torch.testing.assert_close(xy, original_xy + 1)
    torch.testing.assert_close(aspect, original_aspect - 1)


def test_heun_has_second_order_convergence_for_state_dependent_velocity():
    class LinearField:
        def encode_photo(self, photo):
            return photo

        def velocity(self, features, image_hw, xy, aspect, time):
            return 1.3 - 0.7 * xy, 0.2 - 0.4 * aspect

    photo = torch.zeros(1, 3, 32, 40, dtype=torch.float64)
    generator = torch.Generator().manual_seed(1741)
    original_xy, original_aspect = geometry_noise(
        1, (9, 7), device="cpu", dtype=photo.dtype, generator=generator
    )
    exact_xy = (original_xy - 1.3 / 0.7) * torch.exp(photo.new_tensor(-0.7))
    exact_xy += 1.3 / 0.7
    exact_aspect = (original_aspect - 0.2 / 0.4) * torch.exp(
        photo.new_tensor(-0.4)
    ) + 0.2 / 0.4
    errors = []

    for steps in (4, 8, 16):
        xy, aspect = sample_geometry(
            LinearField(), photo, grid_hw=(9, 7), steps=steps, seed=1741
        )
        error = (xy - exact_xy).square().mean()
        error += (aspect - exact_aspect).square().mean()
        errors.append(float(error.sqrt()))

    assert 3.5 < errors[0] / errors[1] < 4.8
    assert 3.5 < errors[1] / errors[2] < 4.8
    assert errors[-1] < 0.001


def test_initial_zero_vector_field_preserves_noise():
    model = GeometryFlow(width=16, embedding=32, condition_channels=16)
    photo = torch.rand(1, 3, 48, 64)
    sampled = sample_geometry(model, photo, grid_hw=(11, 9), steps=2, seed=938)
    generator = torch.Generator().manual_seed(938)
    original = geometry_noise(
        1, (11, 9), device="cpu", dtype=photo.dtype, generator=generator
    )
    torch.testing.assert_close(sampled[0], original[0], rtol=0, atol=0)
    torch.testing.assert_close(sampled[1], original[1], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_geometry_flow_backward_and_sampling():
    model = GeometryFlow(width=16, embedding=32, condition_channels=16).cuda()
    photo = torch.rand(1, 3, 64, 80, device="cuda")
    state = torch.rand(1, 2, 19, 13, device="cuda")
    velocity, aspect = model(
        photo,
        state,
        torch.zeros(1, device="cuda"),
        torch.full((1,), 0.5, device="cuda"),
    )
    loss, _ = matching_loss(
        velocity, aspect, torch.ones_like(state), torch.ones_like(aspect)
    )
    loss.backward()
    assert torch.isfinite(loss)
    result = sample_geometry(model, photo, grid_hw=(19, 13), steps=2)
    assert torch.isfinite(result[0]).all()
    assert torch.isfinite(result[1]).all()
