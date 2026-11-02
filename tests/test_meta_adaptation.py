import copy
import inspect

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.cyclic_equivariance import CyclicConfig, CyclicPageMap
from oneshotscan.geometry.meta_adaptation import (
    AdaptationConfig,
    adapt_parameters,
    consistency_loss,
    functional_prediction,
    homography_view,
    load_adaptation_model,
    normalization_parameter_names,
    probe_homography,
    save_adaptation_model,
    transform_positions,
)


class SmallProbeLearner(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 8, 3, padding=1)
        self.normalization = nn.GroupNorm(2, 8)
        self.geometry = nn.Conv2d(8, 2, 1)
        self.aspect = nn.Linear(8, 1)

    def forward(self, image):
        features = F.silu(self.normalization(self.features(image)))
        pooled = F.adaptive_avg_pool2d(features, (5, 5))
        mapping = 0.5 + 0.2 * self.geometry(pooled).tanh().permute(0, 2, 3, 1)
        aspect = self.aspect(features.mean(dim=(-2, -1)))[:, 0]
        return mapping, aspect


def small_problem(dtype=torch.float64, device="cpu"):
    torch.manual_seed(731)
    model = SmallProbeLearner().to(dtype=dtype, device=device)
    image = torch.rand(1, 3, 17, 17, dtype=dtype, device=device)
    config = AdaptationConfig(learning_rate=0.01, coordinate_scale=10)
    return model, image, probe_homography(312), config


@pytest.mark.parametrize("seed", [0, 11, 49123, 2**63 - 1])
def test_probes_are_reproducible_and_preserve_the_whole_source_frame(seed):
    matrix = probe_homography(seed)
    np.testing.assert_array_equal(matrix, probe_homography(seed))
    assert np.linalg.det(matrix) > 0
    corners = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=torch.float64)
    projected = transform_positions(corners, matrix)
    assert projected.min() >= 0.06 - 1e-12
    assert projected.max() <= 0.94 + 1e-12


@pytest.mark.parametrize("seed", [-1, True, 2**63, 0.5])
def test_bad_probe_seeds_are_rejected(seed):
    with pytest.raises(ValueError, match="seed"):
        probe_homography(seed)


def test_position_transform_round_trip_preserves_unclipped_coordinates():
    positions = torch.tensor([[-0.1, 0.3], [1.1, 0.8]], dtype=torch.float64)
    matrix = probe_homography(19)
    recovered = transform_positions(
        transform_positions(positions, matrix), np.linalg.inv(matrix)
    )
    torch.testing.assert_close(recovered, positions, atol=1e-14, rtol=1e-14)


def test_probe_resampling_uses_pixel_centers_for_identity_and_pixel_translation():
    torch.manual_seed(42)
    image = torch.rand(1, 3, 17, 17, dtype=torch.float64)
    actual = homography_view(image, np.eye(3))
    torch.testing.assert_close(actual, image, atol=2e-14, rtol=0)
    matrix = np.eye(3)
    matrix[0, 2] = 1 / 17
    translated = homography_view(image, matrix)
    torch.testing.assert_close(translated[..., 1:], image[..., :-1], atol=2e-14, rtol=0)


@pytest.mark.parametrize(
    "matrix",
    [np.zeros((3, 3)), np.eye(2), np.full((3, 3), np.nan)],
)
def test_singular_or_malformed_probes_are_rejected(matrix):
    with pytest.raises(ValueError, match="matrix"):
        transform_positions(torch.ones(2, 2), matrix)


def test_projective_horizon_and_unfixed_or_non_rgb_inputs_are_rejected():
    matrix = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)

    with pytest.raises(ValueError, match="horizon"):
        transform_positions(torch.zeros(1, 2), matrix)

    for image in (
        torch.ones(2, 3, 17, 17),
        torch.ones(1, 3, 17, 16),
        torch.full((1, 3, 17, 17), 1.1),
        torch.rand(1, 3, 17, 17, requires_grad=True),
    ):
        with pytest.raises(ValueError, match="RGB"):
            homography_view(image, np.eye(3))


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_both_correct_and_wrong_coherent_maps_have_zero_consistency(turns):
    axis = torch.linspace(0.1, 0.9, 9, dtype=torch.float64)
    v, u = torch.meshgrid(axis, axis, indexing="ij")
    target = torch.stack((u, v), dim=-1)[None]
    wrong = 0.25 + target * 0.4
    aspect = torch.tensor([0.4], dtype=torch.float64)
    matrix = probe_homography(509)
    config = AdaptationConfig()

    for original in (target, wrong):
        transformed = torch.rot90(
            transform_positions(original, matrix), turns, dims=(1, 2)
        )
        loss, _ = consistency_loss(
            (original, aspect),
            (transformed, (-1) ** turns * aspect),
            matrix,
            config,
        )
        assert abs(float(loss)) < 1e-10

    wrong_error = torch.linalg.vector_norm((wrong - target) * 640, dim=-1)
    assert wrong_error.median() > 100


def test_inference_update_matches_manual_clipped_sgd_without_state_mutation():
    model, image, matrix, config = small_problem()
    fast_names = normalization_parameter_names(model)
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    initial = copy.deepcopy(model.state_dict())

    for parameter in parameters.values():
        parameter.grad = torch.full_like(parameter, 0.37)

    original = model(image)
    transformed = model(homography_view(image, matrix))
    loss, _ = consistency_loss(original, transformed, matrix, config)
    gradients = torch.autograd.grad(loss, [parameters[name] for name in fast_names])
    norm = torch.sqrt(sum(value.square().sum() for value in gradients) + 1e-12)
    multiplier = (config.gradient_clip / norm).clamp(max=1)
    expected = {
        name: parameters[name] - config.learning_rate * multiplier * gradient
        for name, gradient in zip(fast_names, gradients)
    }
    adapted = adapt_parameters(model, image, matrix, config)

    for name, parameter in parameters.items():
        torch.testing.assert_close(
            model.state_dict()[name], initial[name], atol=0, rtol=0
        )
        torch.testing.assert_close(
            parameter.grad, torch.full_like(parameter, 0.37), atol=0, rtol=0
        )
        reference = expected[name] if name in fast_names else parameter
        torch.testing.assert_close(adapted.parameters[name], reference, atol=0, rtol=0)

    for name, value in buffers.items():
        torch.testing.assert_close(adapted.buffers[name], value, atol=0, rtol=0)

    for actual, reference in zip(adapted.before_prediction, original):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    assert adapted.diagnostics["fast_parameter_delta_norm"] > 0
    assert adapted.diagnostics["geometry_annotation_access"] is False
    assert adapted.diagnostics["cross_image_parameter_carryover"] is False
    assert set(inspect.signature(adapt_parameters).parameters) == {
        "model",
        "image",
        "matrix",
        "config",
        "differentiable",
    }


def test_query_order_and_other_query_updates_cannot_change_a_prediction():
    model, image, matrix, config = small_problem()
    first = adapt_parameters(model, image, matrix, config)
    adapt_parameters(model, 1 - image, probe_homography(81), config)
    repeated = adapt_parameters(model, image, matrix, config)

    for name in first.parameters:
        torch.testing.assert_close(
            repeated.parameters[name], first.parameters[name], atol=0, rtol=0
        )


@pytest.mark.parametrize("steps", [1, 3])
def test_inference_updates_are_finite_and_disposable_for_multiple_steps(steps):
    model, image, matrix, _ = small_problem()
    config = AdaptationConfig(steps=steps, learning_rate=0.001, coordinate_scale=10)
    adapted = adapt_parameters(model, image, matrix, config)
    prediction = functional_prediction(
        model, adapted.parameters, adapted.buffers, image
    )
    assert len(adapted.diagnostics["trace"]) == steps
    assert all(torch.isfinite(value).all() for value in prediction)


def test_meta_gradient_contains_the_inner_update_derivative():
    model, image, matrix, config = small_problem()
    parameters = dict(model.named_parameters())
    adapted = adapt_parameters(model, image, matrix, config, differentiable=True)
    prediction = functional_prediction(
        model, adapted.parameters, adapted.buffers, image
    )
    outer = prediction[0].square().mean() + prediction[1].square().mean()
    second_order = torch.autograd.grad(outer, tuple(parameters.values()))
    first_order_parameters = {
        name: value + (adapted.parameters[name] - value).detach()
        for name, value in parameters.items()
    }
    prediction = functional_prediction(
        model, first_order_parameters, adapted.buffers, image
    )
    first_order_outer = prediction[0].square().mean() + prediction[1].square().mean()
    first_order = torch.autograd.grad(first_order_outer, tuple(parameters.values()))
    difference = sum(
        (actual - approximate).square().sum()
        for actual, approximate in zip(second_order, first_order)
    )
    assert all(torch.isfinite(value).all() for value in second_order)
    assert difference > 1e-10

    parameter = model.normalization.weight
    original = parameter.detach().clone()
    finite_difference_losses = []
    epsilon = 1e-5

    for offset in (-epsilon, epsilon):
        with torch.no_grad():
            parameter.copy_(original)
            parameter[0] += offset

        adapted = adapt_parameters(model, image, matrix, config)
        prediction = functional_prediction(
            model, adapted.parameters, adapted.buffers, image
        )
        finite_difference_losses.append(
            float(
                (prediction[0].square().mean() + prediction[1].square().mean()).detach()
            )
        )

    with torch.no_grad():
        parameter.copy_(original)

    numerical = (finite_difference_losses[1] - finite_difference_losses[0]) / (
        2 * epsilon
    )
    index = tuple(parameters).index("normalization.weight")
    np.testing.assert_allclose(
        float(second_order[index][0]), numerical, rtol=2e-5, atol=1e-7
    )


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_adaptation_requires_a_deliberate_gradient_context(context):
    model, image, matrix, config = small_problem()

    with context(), pytest.raises(ValueError, match="gradient context"):
        adapt_parameters(model, image, matrix, config)


@pytest.mark.parametrize(
    "options",
    [
        {"steps": 0},
        {"steps": True},
        {"steps": 4},
        {"learning_rate": 2},
        {"gradient_clip": 0},
        {"coordinate_scale": float("nan")},
        {"robust_epsilon": -1},
        {"probe_seed": -1},
    ],
)
def test_configuration_rejects_unreviewed_update_ranges(options):
    with pytest.raises(ValueError, match="configuration"):
        AdaptationConfig(**options)


@pytest.mark.parametrize("regime", ["meta", "joint"])
def test_checkpoint_replays_the_shared_learner_and_update_configuration(
    tmp_path, regime
):
    torch.manual_seed(91)
    model = CyclicPageMap(
        CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    ).eval()
    config = AdaptationConfig()
    path = tmp_path / "adaptation.pt"
    save_adaptation_model(path, model, config, regime)
    loaded, loaded_config, loaded_regime = load_adaptation_model(path)
    image = torch.rand(1, 3, 65, 65)

    with torch.inference_mode():
        for expected, actual in zip(model(image), loaded.eval()(image)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    assert loaded_config == config
    assert loaded_regime == regime


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_real_learner_supports_finite_second_order_cuda_updates():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(109)
        model = CyclicPageMap(
            CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
        ).cuda()
        image = torch.rand(1, 3, 65, 65, device="cuda")
        adapted = adapt_parameters(
            model, image, probe_homography(31), AdaptationConfig(), differentiable=True
        )
        prediction = functional_prediction(
            model, adapted.parameters, adapted.buffers, image
        )
        loss = prediction[0].square().mean() + prediction[1].square().mean()
        loss.backward()

        for parameter in (
            model.lift[0].weight,
            model.geometry.weight,
            model.aspect.weight,
        ):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
