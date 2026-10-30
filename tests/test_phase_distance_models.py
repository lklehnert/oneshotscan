import pytest
import torch
from torch.nn import functional as functional

from oneshotscan.geometry.phase_distance_models import (
    DeterministicGridAverage,
    bilinear_feature_sample,
    PairwiseDistanceModel,
    PeriodicCoordinateModel,
    pairwise_distance_loss,
    periodic_field_loss,
)


@pytest.fixture(autouse=True)
def single_threaded_torch():
    before = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.set_num_threads(before)


@pytest.mark.parametrize("spatial_hw", [(7, 9), (8, 8), (5, 13)])
def test_explicit_context_pool_matches_adaptive_bins_and_cpu_derivatives(spatial_hw):
    features = torch.rand(2, 3, *spatial_hw, dtype=torch.float64, requires_grad=True)
    expected = functional.adaptive_avg_pool2d(features, (4, 4))
    actual = DeterministicGridAverage()(features)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    expected_gradient = torch.autograd.grad(
        expected.square().sum(), features, retain_graph=True
    )[0]
    actual_gradient = torch.autograd.grad(actual.square().sum(), features)[0]
    torch.testing.assert_close(
        actual_gradient, expected_gradient, atol=1e-12, rtol=1e-12
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_explicit_context_pool_cuda_gradients_repeat_under_strict_determinism():
    features = torch.rand(2, 3, 7, 9, device="cuda", requires_grad=True)
    pool = DeterministicGridAverage()
    first = pool(features)
    expected = functional.adaptive_avg_pool2d(features.detach(), (4, 4))
    torch.testing.assert_close(first, expected)
    first_gradient = torch.autograd.grad(first.square().sum(), features)[0]
    second_gradient = torch.autograd.grad(pool(features).square().sum(), features)[0]
    assert torch.equal(first_gradient, second_gradient)


def test_explicit_bilinear_values_and_cpu_derivatives_match_library_sampling():
    torch.manual_seed(1231)
    features = torch.rand(2, 5, 7, 9, dtype=torch.float64, requires_grad=True)
    queries = torch.empty(2, 31, 2, dtype=torch.float64).uniform_(-0.1, 1.1)
    queries.requires_grad_(True)
    expected = functional.grid_sample(
        features, (queries * 2 - 1)[:, None], align_corners=False
    )[:, :, 0].transpose(1, 2)
    actual = bilinear_feature_sample(features, queries)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    expected_gradients = torch.autograd.grad(
        expected.square().sum(), (features, queries), retain_graph=True
    )
    actual_gradients = torch.autograd.grad(actual.square().sum(), (features, queries))

    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(
            actual_gradient, expected_gradient, atol=1e-11, rtol=1e-11
        )


def test_bilinear_sampling_preserves_zero_padding_at_image_edges():
    features = torch.ones(1, 1, 4, 4)
    queries = torch.tensor([[[0, 0], [1, 1], [0.5, 0.5], [-1, 0.5]]])
    values = bilinear_feature_sample(features, queries)
    torch.testing.assert_close(values[0, :, 0], torch.tensor([0.25, 0.25, 1, 0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_bilinear_gradients_repeat_bitwise_with_strict_determinism():
    torch.manual_seed(1237)
    features = torch.rand(2, 5, 7, 9, device="cuda", requires_grad=True)
    queries = torch.empty(2, 31, 2, device="cuda").uniform_(-0.1, 1.1)
    queries.requires_grad_(True)
    first = bilinear_feature_sample(features, queries)
    first_gradients = torch.autograd.grad(first.square().sum(), (features, queries))
    second = bilinear_feature_sample(features, queries)
    second_gradients = torch.autograd.grad(second.square().sum(), (features, queries))

    for first_gradient, second_gradient in zip(
        first_gradients, second_gradients, strict=True
    ):
        assert torch.equal(first_gradient, second_gradient)


def test_periodic_loss_reaches_rgb_features_and_has_no_supplied_geometry_prefix():
    model = PeriodicCoordinateModel(width=32, hidden=64)
    image = torch.rand(2, 3, 64, 64)
    queries = torch.rand(2, 21, 2)
    predicted = model(image, queries)
    assert predicted["codes"].shape == (2, 21, 2, 4, 2)
    loss, terms = periodic_field_loss(
        predicted,
        torch.rand_like(queries),
        torch.rand(2, 21) > 0.3,
        torch.tensor([0.7, 1.4]),
    )
    loss.backward()
    gradient = model.memory.features[0].weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert set(terms) == {
        "circular",
        "harmonic_consistency",
        "modulation",
        "foreground",
        "aspect",
    }


def test_distance_prediction_is_symmetric_and_permutation_equivariant():
    torch.manual_seed(1223)
    model = PairwiseDistanceModel(width=32, layers=1).eval()
    image = torch.rand(2, 3, 64, 64)
    queries = torch.rand(2, 13, 2)
    permutation = torch.randperm(13)
    predicted = model(image, queries)
    permuted = model(image, queries[:, permutation])

    for key in ("squared_distances", "sigma"):
        torch.testing.assert_close(predicted[key], predicted[key].transpose(-1, -2))
        expected = predicted[key][:, permutation][:, :, permutation]
        torch.testing.assert_close(permuted[key], expected, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(
            predicted[key].diagonal(dim1=-1, dim2=-2), torch.zeros(2, 13)
        )


def test_distance_loss_reaches_rgb_features():
    model = PairwiseDistanceModel(width=32, layers=1)
    image = torch.rand(2, 3, 64, 64)
    queries = torch.rand(2, 13, 2)
    predicted = model(image, queries)
    loss, terms = pairwise_distance_loss(
        predicted, torch.rand_like(queries), torch.tensor([0.7, 1.4])
    )
    loss.backward()
    gradient = model.memory.features[0].weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert set(terms) == {"squared_distance_mse", "sigma_calibration"}


@pytest.mark.parametrize("kind", ["periodic", "distance"])
def test_model_configuration_and_weights_roundtrip(kind):
    if kind == "periodic":
        model = PeriodicCoordinateModel(width=32, hidden=64).eval()
    else:
        model = PairwiseDistanceModel(width=32, layers=1).eval()

    restored = type(model)(**model.configuration).eval()
    restored.load_state_dict(model.state_dict())
    image = torch.rand(1, 3, 64, 64)
    queries = torch.rand(1, 9, 2)
    first = model(image, queries)
    second = restored(image, queries)

    for key in first:
        torch.testing.assert_close(first[key], second[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("kind", ["periodic", "distance"])
def test_cuda_forward_backward_uses_only_rgb_and_source_query_positions(kind):
    image = torch.rand(2, 3, 64, 64, device="cuda")
    queries = torch.rand(2, 13, 2, device="cuda")
    target = torch.rand_like(queries)
    ratio = torch.tensor([0.7, 1.4], device="cuda")

    if kind == "periodic":
        model = PeriodicCoordinateModel(width=32, hidden=64).cuda()
        prediction = model(image, queries)
        loss, _ = periodic_field_loss(
            prediction, target, torch.ones(2, 13, device="cuda"), ratio
        )
    else:
        model = PairwiseDistanceModel(width=32, layers=1).cuda()
        prediction = model(image, queries)
        loss, _ = pairwise_distance_loss(prediction, target, ratio)

    loss.backward()
    assert torch.isfinite(model.memory.features[0].weight.grad).all()
