"""Endpoint diffusion mathematics, local evidence, replay and CUDA gradients."""

from contextlib import contextmanager

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.coordinate_diffusion import (
    COORDINATE_DIFFUSION_SCHEMA,
    CoordinateDiffusionConfig,
    CoordinateDenoiser,
    CosineCoordinateSchedule,
    FixedLinearResize,
    bilinear_feature_sample,
    material_grid,
    sample_coordinate_model,
)


@pytest.mark.parametrize(
    "settings",
    [
        {"image_edge": 32},
        {"image_edge": 65},
        {"width": 10},
        {"width": True},
        {"grid_hw": (8, 13)},
        {"grid_hw": None},
        {"diffusion_steps": 1},
        {"diffusion_steps": 2.5},
    ],
)
def test_configuration_rejects_invalid_shapes_and_times(settings):
    with pytest.raises(ValueError):
        CoordinateDiffusionConfig(**settings)


def tiny_model(device="cpu"):
    config = CoordinateDiffusionConfig(
        image_edge=64, width=8, grid_hw=(17, 13), diffusion_steps=16
    )
    return CoordinateDenoiser(config).to(device)


@contextmanager
def deterministic_runtime():
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def test_gather_sampler_matches_reference_values_and_both_gradients():
    torch.manual_seed(13)
    features = torch.randn(2, 3, 7, 9, dtype=torch.float64, requires_grad=True)
    grid = torch.rand(2, 2, 5, 6, dtype=torch.float64) * 2.6 - 1.3
    grid.requires_grad_()
    reference = F.grid_sample(features, grid.permute(0, 2, 3, 1), align_corners=True)
    actual = bilinear_feature_sample(features, grid)
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
    weights = torch.randn_like(actual)
    expected_gradients = torch.autograd.grad(
        (reference * weights).sum(), (features, grid)
    )
    actual_gradients = torch.autograd.grad((actual * weights).sum(), (features, grid))

    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(
            actual_gradient, expected_gradient, rtol=1e-11, atol=1e-11
        )


def test_sampler_identity_corners_outside_support_and_noncontiguous_input():
    features = torch.randn(2, 7, 9, 3, dtype=torch.float64).permute(0, 3, 1, 2)
    assert not features.is_contiguous()
    grid = material_grid(7, 9, dtype=torch.float64).expand(2, -1, -1, -1)
    actual = bilinear_feature_sample(features, grid)
    torch.testing.assert_close(actual, features, rtol=0, atol=1e-12)
    outside = torch.full((2, 2, 4, 5), 3.0, dtype=torch.float64)
    assert torch.count_nonzero(bilinear_feature_sample(features, outside)) == 0


def test_float32_sampler_matches_reference_on_fractional_identity_coordinates():
    generator = torch.Generator().manual_seed(83)
    features = torch.randn(2, 7, 9, 3, generator=generator).permute(0, 3, 1, 2)
    grid = material_grid(7, 9).expand(2, -1, -1, -1)
    expected = F.grid_sample(features, grid.permute(0, 2, 3, 1), align_corners=True)
    actual = bilinear_feature_sample(features, grid)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_sampler_coordinate_gradient_has_a_numeric_check():
    features = torch.randn(1, 2, 4, 5, dtype=torch.float64, requires_grad=True)
    grid = torch.tensor(
        [[[[-0.43, 0.19], [0.65, -0.22]], [[0.11, -0.37], [0.52, 0.28]]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(bilinear_feature_sample, (features, grid))


def test_sampler_requires_matching_features_and_two_coordinate_channels():
    features = torch.zeros(1, 3, 4, 5)

    with pytest.raises(ValueError):
        bilinear_feature_sample(features, torch.zeros(1, 3, 7, 9))

    with pytest.raises(ValueError):
        bilinear_feature_sample(features, torch.zeros(2, 2, 7, 9))

    with pytest.raises(ValueError):
        bilinear_feature_sample(features, torch.zeros(1, 2, 7, 9).double())


@pytest.mark.parametrize("source_hw", [(3, 5), (1, 5), (3, 1), (1, 1)])
def test_fixed_resize_matches_corner_aligned_interpolation(source_hw):
    value = torch.randn(2, 3, *source_hw, dtype=torch.float64)
    resize = FixedLinearResize(source_hw, (9, 7)).double()
    expected = F.interpolate(value, (9, 7), mode="bilinear", align_corners=True)
    torch.testing.assert_close(resize(value), expected, rtol=1e-6, atol=1e-6)


def test_schedule_has_finite_strictly_decreasing_positive_variances():
    schedule = CosineCoordinateSchedule(1000)
    assert torch.isfinite(schedule.alpha_bar).all()
    assert (schedule.alpha_bar > 0).all()
    assert (schedule.alpha_bar < 1).all()
    assert (torch.diff(schedule.alpha_bar) < 0).all()


def test_reverse_sampling_with_a_perfect_endpoint_preserves_the_trajectory():
    schedule = CosineCoordinateSchedule(100).double()
    clean = torch.randn(2, 2, 9, 13, dtype=torch.float64)
    noise = torch.randn_like(clean)
    times = [99, 73, 31, 0, -1]
    state = schedule.add_noise(clean, torch.tensor([99, 99]), noise)

    for timestep, previous in zip(times[:-1], times[1:], strict=True):
        state = schedule.reverse_step(state, clean, timestep, previous)
        expected = (
            schedule.add_noise(clean, torch.tensor([previous, previous]), noise)
            if previous >= 0
            else clean
        )
        torch.testing.assert_close(state, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("current,previous", [(0, 0), (1, 2), (4, -2), (100, 1)])
def test_reverse_sampling_rejects_nonsequential_or_out_of_range_times(
    current, previous
):
    schedule = CosineCoordinateSchedule(100)
    grid = torch.zeros(1, 2, 9, 9)

    with pytest.raises(ValueError):
        schedule.reverse_step(grid, grid, current, previous)


def test_endpoint_gradient_reaches_image_attention_time_and_state_branches():
    torch.manual_seed(71)
    model = tiny_model()
    image = torch.rand(2, 3, 64, 64)
    noisy = torch.randn(2, 2, 17, 13, requires_grad=True)
    proposal = material_grid(17, 13).expand(2, -1, -1, -1).clone()
    proposal.requires_grad_()
    prediction = model(image, noisy, torch.tensor([1, 15]), proposal)
    assert prediction["grid"].shape == (2, 2, 17, 13)
    assert prediction["log_aspect"].shape == (2,)
    assert prediction["mask_logits"].shape == (2, 1, 8, 8)
    loss = (
        prediction["grid"].square().mean()
        + prediction["log_aspect"].square().mean()
        + prediction["mask_logits"].square().mean()
    )
    loss.backward()
    parameters = [
        model.image_stages[0].down.weight,
        model.attention.key.weight,
        model.time_embedding[0].weight,
        model.state_input.weight,
        model.endpoint_head.weight,
    ]

    for parameter in parameters:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0

    assert noisy.grad is not None
    assert torch.count_nonzero(noisy.grad) > 0
    assert proposal.grad is None


def test_spatial_image_evidence_changes_the_map_with_global_features_fixed():
    torch.manual_seed(73)
    model = tiny_model().eval()
    image = torch.rand(1, 3, 64, 64)
    encoding = model.encode(image)
    encoding["global"] = torch.zeros_like(encoding["global"])
    grid = material_grid(17, 13)
    timestep = torch.tensor([7])
    first = model.forward_state(encoding, grid, timestep, grid)["grid"]
    perturbed = dict(encoding)
    perturbed["local"] = encoding["local"] + torch.randn_like(encoding["local"]) * 0.2
    second = model.forward_state(perturbed, grid, timestep, grid)["grid"]
    assert float((first - second).abs().max().detach()) > 1e-5


def test_complete_boundary_is_predicted_and_not_frozen_to_the_initial_grid():
    model = tiny_model().eval()
    image = torch.rand(1, 3, 64, 64)
    grid = material_grid(17, 13)
    times = torch.tensor([4])
    first = model(image, grid, times, grid)["grid"].detach()

    with torch.no_grad():
        model.endpoint_head.bias[0] += 0.1

    second = model(image, grid, times, grid)["grid"].detach()
    torch.testing.assert_close(
        second[:, 0] - first[:, 0], torch.full_like(first[:, 0], 0.1)
    )
    torch.testing.assert_close(second[:, 1], first[:, 1])


def test_safe_checkpoint_roundtrip_replays_the_endpoint(tmp_path):
    model = tiny_model().eval()
    image = torch.rand(1, 3, 64, 64)
    grid = material_grid(17, 13)
    times = torch.tensor([9])
    expected = model(image, grid, times, grid)
    path = tmp_path / "endpoint.pt"
    torch.save(
        {
            "schema": COORDINATE_DIFFUSION_SCHEMA,
            "config": model.configuration(),
            "model": model.state_dict(),
        },
        path,
    )
    payload = torch.load(path, weights_only=True)
    assert payload["schema"] == COORDINATE_DIFFUSION_SCHEMA
    restored = CoordinateDenoiser(CoordinateDiffusionConfig(**payload["config"]))
    restored.load_state_dict(payload["model"], strict=True)
    restored.eval()
    actual = restored(image, grid, times, grid)

    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


class RecordingOracle(nn.Module):
    """A known endpoint tests the sampler without claiming RGB accuracy."""

    def __init__(self):
        super().__init__()
        self.config = CoordinateDiffusionConfig(
            image_edge=64, width=8, grid_hw=(17, 13), diffusion_steps=16
        )
        self.calls = []
        self.endpoint = material_grid(17, 13) * 0.7 + 0.08

    def encode(self, image):
        return {"image": image}

    def forward_state(self, encoding, state, times, proposal):
        self.calls.append((state.clone(), times.clone(), proposal.clone()))
        batch = encoding["image"].shape[0]
        return {
            "grid": self.endpoint.expand(batch, -1, -1, -1).clone(),
            "log_aspect": torch.zeros(batch),
            "mask_logits": torch.zeros(batch, 1, 8, 8),
        }


def test_sampler_updates_state_and_feeds_back_its_own_previous_endpoint():
    model = RecordingOracle()
    image = torch.rand(1, 3, 64, 64)
    result = sample_coordinate_model(model, image, steps=4, seed=19, trace=True)
    assert [int(call[1][0]) for call in model.calls] == [15, 10, 5, 0]
    initial = torch.randn((1, 2, 17, 13), generator=torch.Generator().manual_seed(19))
    torch.testing.assert_close(model.calls[0][0], initial, rtol=0, atol=0)
    torch.testing.assert_close(model.calls[0][2], material_grid(17, 13))
    schedule = CosineCoordinateSchedule(16)
    state = initial
    times = [15, 10, 5, 0, -1]

    for index, (timestep, previous) in enumerate(
        zip(times[:-1], times[1:], strict=True)
    ):
        torch.testing.assert_close(model.calls[index][0], state)
        state = schedule.reverse_step(state, model.endpoint, timestep, previous)

        if index > 0:
            torch.testing.assert_close(model.calls[index][2], model.endpoint)

    torch.testing.assert_close(result["grid"], model.endpoint, rtol=0, atol=0)
    assert len(result["sampling_trace"]) == 4
    assert result["sampling_seed"] == 19


def test_direct_control_uses_a_zero_time_and_its_current_geometry_only():
    model = RecordingOracle()
    image = torch.rand(1, 3, 64, 64)
    first = sample_coordinate_model(model, image, steps=3, seed=1, kind="direct")
    assert all(int(call[1][0]) == 0 for call in model.calls)

    for state, _, proposal in model.calls:
        torch.testing.assert_close(state, proposal, rtol=0, atol=0)

    second = sample_coordinate_model(model, image, steps=3, seed=2, kind="direct")
    torch.testing.assert_close(first["grid"], second["grid"], rtol=0, atol=0)


def test_seeded_real_model_sampling_is_replayable():
    model = tiny_model().eval()
    image = torch.rand(1, 3, 64, 64)
    first = sample_coordinate_model(model, image, steps=4, seed=31, trace=True)
    second = sample_coordinate_model(model, image, steps=4, seed=31, trace=True)
    torch.testing.assert_close(first["grid"], second["grid"], rtol=0, atol=0)
    assert first["sampling_trace"] == second["sampling_trace"]


@pytest.mark.parametrize(
    "settings", [{"steps": 0}, {"steps": 17}, {"seed": -1}, {"kind": "velocity"}]
)
def test_sampler_rejects_invalid_configuration(settings):
    model = tiny_model().eval()

    with pytest.raises(ValueError):
        sample_coordinate_model(model, torch.rand(1, 3, 64, 64), **settings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_gather_sampler_cuda_backward_is_strictly_deterministic():
    with deterministic_runtime():
        features = torch.randn(2, 4, 13, 17, device="cuda", requires_grad=True)
        grid = torch.rand(2, 2, 9, 11, device="cuda") * 2.5 - 1.25
        grid.requires_grad_()
        first = bilinear_feature_sample(features, grid)
        first_gradients = torch.autograd.grad(first.square().sum(), (features, grid))
        second = bilinear_feature_sample(features, grid)
        second_gradients = torch.autograd.grad(second.square().sum(), (features, grid))
        torch.testing.assert_close(first, second, rtol=0, atol=0)

        for first_gradient, second_gradient in zip(
            first_gradients, second_gradients, strict=True
        ):
            torch.testing.assert_close(first_gradient, second_gradient, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_full_denoiser_cuda_backward_supports_deterministic_training():
    with deterministic_runtime():
        model = tiny_model("cuda")
        image = torch.rand(2, 3, 64, 64, device="cuda")
        grid = material_grid(17, 13, device="cuda").expand(2, -1, -1, -1)
        prediction = model(
            image, torch.randn_like(grid), torch.tensor([2, 15], device="cuda"), grid
        )
        prediction["grid"].square().mean().backward()
        gradient = model.image_stages[0].down.weight.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cpu_and_cuda_sampling_agree_with_the_same_initial_noise():
    with deterministic_runtime():
        model = tiny_model().eval()
        gpu_model = tiny_model("cuda").eval()
        gpu_model.load_state_dict(model.state_dict())
        image = torch.rand(1, 3, 64, 64)
        cpu = sample_coordinate_model(model, image, steps=4, seed=41)
        gpu = sample_coordinate_model(gpu_model, image.cuda(), steps=4, seed=41)
        torch.testing.assert_close(cpu["grid"], gpu["grid"].cpu(), rtol=1e-5, atol=1e-5)
