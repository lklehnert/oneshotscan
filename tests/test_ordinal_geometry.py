"""New comparison-classifier invariants and numerical ordinal controls."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.ordinal_geometry import (
    TripletRGBComparator,
    ordered_comparisons,
    realize_ordinal_geometry,
)


def similarity_errors(predicted, reference):
    first = predicted - predicted.mean(axis=0)
    second = reference - reference.mean(axis=0)
    left, singular_values, right = np.linalg.svd(first.T @ second)
    rotation = left @ right
    scale = singular_values.sum() / np.square(first).sum()
    return np.linalg.norm(first @ rotation * scale - second, axis=-1)


def test_oracle_triplet_order_and_noise_control():
    points = np.random.default_rng(7).uniform(size=(100, 2))
    triples = ordered_comparisons(points, 10000)
    distances = np.square(points[triples[:, 0, None]] - points[triples[:, 1:]]).sum(
        axis=-1
    )

    assert (distances[:, 0] < distances[:, 1]).all()
    assert (np.diff(np.sort(triples, axis=1), axis=1) > 0).all()
    noisy = ordered_comparisons(points, 10000, flip_probability=0.1)
    distances = np.square(points[noisy[:, 0, None]] - points[noisy[:, 1:]]).sum(axis=-1)
    assert 0.08 < (distances[:, 0] > distances[:, 1]).mean() < 0.12


def test_comparator_is_antisymmetric_and_encodes_photo_once():
    torch.manual_seed(11)
    model = TripletRGBComparator(width=8).eval()
    image = torch.rand(2, 3, 64, 64)
    points = torch.rand(2, 7, 3, 2) * 1.8 - 0.9
    encoded = model.encode(image)
    first = model.compare_encoded(encoded, points)
    swapped = model.compare_encoded(encoded, points[:, :, [0, 2, 1]])

    assert first.shape == (2, 7)
    torch.testing.assert_close(first, -swapped, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(first, model(image, points))


def test_comparator_has_finite_rgb_and_parameter_gradients():
    torch.manual_seed(13)
    model = TripletRGBComparator(width=8)
    image = torch.rand(1, 3, 64, 64, requires_grad=True)
    points = torch.rand(1, 8, 3, 2) * 1.8 - 0.9
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(image, points),
        torch.tensor([[0, 1, 0, 1, 1, 0, 1, 0]], dtype=torch.float32),
    )
    loss.backward()

    assert torch.isfinite(image.grad).all()
    assert float(image.grad.abs().sum()) > 0
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_exact_comparisons_improve_a_distorted_numeric_fixture():
    generator = np.random.default_rng(17)
    reference = generator.uniform(size=(64, 2))
    initial = reference @ np.array([[1.6, 0.6], [0.1, 0.8]])
    initial[:, 1] += 0.15 * np.sin(reference[:, 0] * np.pi)
    triples = ordered_comparisons(reference, 16000)
    before = similarity_errors(initial, reference)
    result = realize_ordinal_geometry(initial, triples, steps=500, batch_size=4096)
    after = similarity_errors(result.coordinates, reference)

    assert np.median(after) < np.median(before) * 0.3
    assert np.quantile(after, 0.95) < 0.04
    assert result.diagnostics["comparison_violation_fraction"] < 0.03
    assert not result.diagnostics["has_boundary_constraints"]
    assert not result.diagnostics["absolute_coordinate_supervision"]
    assert not result.diagnostics["metric_distance_inputs"]


@pytest.mark.parametrize("width", [0, 7, 9, True])
def test_invalid_network_width(width):
    with pytest.raises(ValueError):
        TripletRGBComparator(width)


def test_invalid_comparison_shape():
    model = TripletRGBComparator(width=8)
    encoded = model.encode(torch.rand(1, 3, 64, 64))

    with pytest.raises(ValueError):
        model.compare_encoded(encoded, torch.rand(1, 5, 2, 2))


@pytest.mark.parametrize("invalid", ["duplicate", "out_of_range", "zero_spread", "nan"])
def test_invalid_ordinal_inputs(invalid):
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triples = np.array([[0, 1, 2]])

    if invalid == "duplicate":
        triples[0] = [0, 0, 1]
    elif invalid == "out_of_range":
        triples[0] = [0, 1, 4]
    elif invalid == "zero_spread":
        points[:] = 0
    elif invalid == "nan":
        points[0, 0] = np.nan

    with pytest.raises(ValueError):
        realize_ordinal_geometry(points, triples, steps=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_comparator_and_ordinal_realization_cuda():
    model = TripletRGBComparator(width=8).cuda()
    image = torch.rand(1, 3, 64, 64, device="cuda")
    points = torch.rand(1, 8, 3, 2, device="cuda") * 1.8 - 0.9
    model(image, points).square().mean().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    reference = np.random.default_rng(23).uniform(size=(16, 2))
    triples = ordered_comparisons(reference, 1024)
    result = realize_ordinal_geometry(reference, triples, steps=10, device="cuda")
    assert np.isfinite(result.coordinates).all()
