"""Training-space, weak-mode, decoder and numerical controls for shape statistics."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.statistical_shape import (
    StatisticalShapeSpace,
    fit_statistical_shape_space,
    load_statistical_shape_space,
)


def training_fixture(count=32, shape=(9, 7), rank=3):
    rng = np.random.default_rng(901)
    dimensions = int(np.prod(shape)) * 2
    modes, _ = np.linalg.qr(rng.normal(size=(dimensions, rank)))
    vertical, horizontal = np.meshgrid(
        np.linspace(0, 1, shape[0]),
        np.linspace(0, 1, shape[1]),
        indexing="ij",
    )
    mean = np.stack((horizontal, vertical), axis=-1)
    coefficients = rng.normal(size=(count, rank)) * np.linspace(0.4, 0.1, rank)
    fields = mean + (coefficients @ modes.T).reshape(count, *shape, 2)
    return fields, mean, modes


def fit_fixture(**kwargs):
    fields, _, _ = training_fixture()
    return fit_statistical_shape_space(
        fields, 3, oversamples=3, power_iterations=2, **kwargs
    )


def test_train_only_basis_reconstructs_new_combinations_of_deformations():
    fields, mean, modes = training_fixture()
    model = fit_statistical_shape_space(fields, 3, oversamples=3, power_iterations=2)
    held_out = mean + (np.array([0.31, -0.18, 0.27]) @ modes.T).reshape(mean.shape)
    labels = torch.from_numpy(held_out)
    coefficients = model.oracle_coefficients(labels)
    reconstructed = model(coefficients)
    assert model.rank == 3
    np.testing.assert_allclose(model.mean.numpy(), fields.mean(axis=0), atol=1e-14)
    np.testing.assert_allclose(reconstructed.numpy(), held_out, atol=2e-13)
    assert model.explained_fraction() == pytest.approx(1.0, abs=1e-12)


def test_complete_randomized_range_matches_dense_centered_svd():
    rng = np.random.default_rng(812)
    fields = rng.normal(size=(23, 9, 7, 2))
    model = fit_statistical_shape_space(
        fields, 5, oversamples=30, power_iterations=0, chunk=7
    )
    centered = fields.reshape(23, -1) - fields.mean(axis=0).reshape(-1)
    _, values, vectors = np.linalg.svd(centered, full_matrices=False)
    projector = vectors[:5].T @ vectors[:5]
    learned = model.components.reshape(5, -1).numpy()
    np.testing.assert_allclose(learned.T @ learned, projector, atol=2e-12)
    np.testing.assert_allclose(model.singular_values.numpy(), values[:5], atol=2e-12)


def test_weak_deformation_modes_survive_power_iterations():
    rng = np.random.default_rng(619)
    left, _ = np.linalg.qr(rng.normal(size=(32, 4)))
    left -= left.mean(axis=0)
    left, _ = np.linalg.qr(left)
    right, _ = np.linalg.qr(rng.normal(size=(126, 4)))
    values = np.array([100, 1, 0.1, 0.001])
    fields = ((left * values) @ right.T).reshape(32, 9, 7, 2)
    model = fit_statistical_shape_space(
        fields, 4, oversamples=4, power_iterations=3, chunk=5
    )
    assert model.rank == 4
    reconstructed = model(model.oracle_coefficients(torch.from_numpy(fields)))
    np.testing.assert_allclose(reconstructed.numpy(), fields, atol=2e-10)


def test_nested_projection_error_does_not_increase_with_rank():
    model = fit_fixture()
    fields, _, _ = training_fixture()
    labels = torch.from_numpy(fields)
    errors = []

    for rank in range(4):
        reconstructed = model(model.oracle_coefficients(labels, rank=rank), rank=rank)
        errors.append(float((reconstructed - labels).square().sum()))

    assert np.all(np.diff(errors) <= 1e-12)
    assert errors[-1] < 1e-20


def test_shape_decoder_backpropagates_to_rgb_predicted_coefficients():
    model = fit_fixture()
    coefficients = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(model, (coefficients,), atol=1e-5)


def test_projection_and_decoder_preserve_batch_dimensions():
    model = fit_fixture()
    coefficients = torch.randn(2, 4, 3, dtype=torch.float64)
    reconstructed = model(coefficients)
    assert reconstructed.shape == (2, 4, 9, 7, 2)
    recovered = model.oracle_coefficients(reconstructed)
    torch.testing.assert_close(recovered, coefficients, atol=1e-12, rtol=1e-12)


def test_rank_zero_is_the_learned_mean_and_is_available_for_constant_fields():
    fields = np.ones((8, 9, 7, 2), dtype=np.float64)
    model = fit_statistical_shape_space(fields, 3)
    assert model.rank == 0
    assert model.explained_fraction() == 1.0
    reconstructed = model(torch.empty((2, 0), dtype=torch.float64))
    torch.testing.assert_close(reconstructed, torch.ones_like(reconstructed))


def test_fitting_does_not_modify_training_arrays():
    fields, _, _ = training_fixture()
    saved = fields.copy()
    fit_statistical_shape_space(fields, 3, oversamples=3, power_iterations=1)
    np.testing.assert_array_equal(fields, saved)


def test_read_only_float32_training_cache_is_supported(tmp_path):
    fields, _, _ = training_fixture()
    path = tmp_path / "training-fields.npy"
    np.save(path, fields.astype(np.float32))
    cache = np.load(path, allow_pickle=False, mmap_mode="r")
    model = fit_statistical_shape_space(cache, 3, oversamples=3, power_iterations=1)
    assert model.rank == 3
    assert model.mean.dtype == torch.float64


def test_seed_repeat_is_reproducible():
    first = fit_fixture(seed=92)
    second = fit_fixture(seed=92)
    torch.testing.assert_close(first.components, second.components, atol=0, rtol=0)
    assert first.fit_metadata == second.fit_metadata


def test_checkpoint_round_trip_uses_weights_only_loader(tmp_path):
    model = fit_fixture()
    path = tmp_path / "shape-space.pt"
    torch.save(model.checkpoint(), path)
    recovered = load_statistical_shape_space(path)
    assert recovered.fit_metadata == model.fit_metadata
    assert recovered.training_shapes == model.training_shapes
    torch.testing.assert_close(recovered.mean, model.mean)
    torch.testing.assert_close(recovered.components, model.components)
    coefficients = torch.randn(2, 3, dtype=torch.float64)
    torch.testing.assert_close(recovered(coefficients), model(coefficients))


@pytest.mark.parametrize("chunk", [1, 7, 100])
def test_streaming_chunk_size_preserves_learned_subspace(chunk):
    fields, _, _ = training_fixture()
    expected = fit_fixture()
    observed = fit_statistical_shape_space(
        fields, 3, oversamples=3, power_iterations=2, chunk=chunk
    )
    points = torch.from_numpy(fields[:3])
    torch.testing.assert_close(
        observed(observed.oracle_coefficients(points)),
        expected(expected.oracle_coefficients(points)),
        atol=2e-12,
        rtol=2e-12,
    )


@pytest.mark.parametrize("rank", [-1, 4, 0.5, True])
def test_rank_outside_fitted_space_is_rejected(rank):
    model = fit_fixture()

    with pytest.raises(ValueError, match="within the fitted subspace"):
        model.oracle_coefficients(model.mean, rank=rank)


def test_constructor_rejects_nonorthogonal_modes():
    mean = np.zeros((3, 3, 2))
    modes = np.ones((2, 3, 3, 2))

    with pytest.raises(ValueError, match="orthonormal"):
        StatisticalShapeSpace(
            mean, modes, [2, 1], training_shapes=4, centered_sum_squares=5
        )


def test_label_projection_rejects_incompatible_tensor_dtype():
    model = fit_fixture()

    with pytest.raises(ValueError, match="fitted tensor frame"):
        model.oracle_coefficients(model.mean.float())


def test_decoder_rejects_nonfinite_coefficients():
    model = fit_fixture()

    with pytest.raises(ValueError, match="Finite shape coefficients"):
        model(torch.tensor([0, np.nan, 0], dtype=torch.float64))


@pytest.mark.parametrize(
    "options",
    [
        {"rank": 0},
        {"rank": 32},
        {"rank": True},
        {"rank": 3, "chunk": 0},
        {"rank": 3, "oversamples": -1},
        {"rank": 3, "power_iterations": -1},
        {"rank": 3, "seed": -1},
    ],
)
def test_invalid_training_settings_are_rejected(options):
    fields, _, _ = training_fixture()

    with pytest.raises(ValueError, match="statistical-fit settings"):
        fit_statistical_shape_space(fields, **options)


def test_nonfinite_training_field_is_rejected():
    fields, _, _ = training_fixture()
    fields[-1, 4, 2, 1] = np.nan

    with pytest.raises(ValueError, match="must be finite"):
        fit_statistical_shape_space(fields, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_statistical_shape_cuda_fit_matches_cpu_projection():
    fields, _, _ = training_fixture()
    cpu = fit_fixture()
    cuda = fit_fixture(device="cuda")
    labels = torch.from_numpy(fields[:3])
    expected = cpu(cpu.oracle_coefficients(labels))
    observed = cuda(cuda.oracle_coefficients(labels.cuda())).cpu()
    torch.testing.assert_close(observed, expected, atol=2e-11, rtol=2e-11)
