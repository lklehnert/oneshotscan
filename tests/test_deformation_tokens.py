import numpy as np
import pytest
import torch

from oneshotscan.geometry.deformation_tokens import (
    DeformationCodec,
    RGBDeformationTokens,
    TokenConfig,
    chart_basis,
)


def small_config(**changes):
    values = dict(
        grid_hw=(17, 13), stages=2, vocabulary=8, width=32, layers=1, image_edge=128
    )
    return TokenConfig(**{**values, **changes})


def test_overlap_reconstructs_every_point_and_gradients():
    codec = DeformationCodec(small_config())
    grid = torch.randn(2, 2, 17, 13, requires_grad=True)
    restored = codec.assemble(codec.patches(grid))
    torch.testing.assert_close(restored, grid)
    restored.sum().backward()
    torch.testing.assert_close(grid.grad, torch.ones_like(grid))
    assert torch.all(codec.overlap_weights.sum(-1) == 1)


def test_affine_split_preserves_rotated_and_reflected_targets():
    codec = DeformationCodec(small_config())
    affine = torch.tensor([[[0.0, 0.4, -0.1], [-0.6, 0.0, 0.2]]])
    grid = codec.affine_grid(affine)
    recovered, residual = codec.split_affine(grid)
    torch.testing.assert_close(recovered, affine, atol=2e-7, rtol=1e-6)
    assert residual.abs().max() < 3e-7


def test_code_indices_round_trip_and_encode_joint_shapes():
    config = small_config()
    books = torch.randn(config.stages, config.vocabulary, config.dimensions)
    books[1] = 0
    codec = DeformationCodec(config, books)
    indices = torch.zeros((1, int(np.prod(config.token_hw)), 2), dtype=torch.long)
    field = codec.decode(indices)
    assert field.shape == (1, 2, 17, 13)
    zeros = torch.zeros_like(field)
    zero_codec = DeformationCodec(config)
    chosen, decoded = zero_codec.encode(zeros)
    assert chosen.shape == indices.shape
    torch.testing.assert_close(decoded, zeros)


def test_chunked_nearest_matches_direct_distance():
    vectors = torch.randn(2, 6, 162)
    centers = torch.randn(8, 162)
    expected = (vectors[:, :, None] - centers).square().sum(-1).argmin(-1)
    actual = DeformationCodec.nearest(vectors, centers, chunk_size=3)
    torch.testing.assert_close(actual, expected)


def test_forward_is_photo_only_and_reconstruction_loss_has_gradients():
    torch.manual_seed(53)
    config = small_config()
    books = torch.randn(2, 8, 162) * 0.01
    model = RGBDeformationTokens(config, books)
    image = torch.rand(2, 3, 128, 128)
    target = chart_basis(config.grid_hw)[:2][None].repeat(2, 1, 1, 1) * 0.7
    prediction = model(image, target=target)
    loss = prediction["classification_loss"]
    loss = loss + (prediction["grid"] - target).square().mean()
    loss.backward()
    assert model.classifiers[-1][-1].weight.grad.abs().sum() > 0
    assert model.image_encoder[0].weight.grad.abs().sum() > 0
    assert not model.codec.books.requires_grad

    model.eval()

    with torch.no_grad():
        photo_only = model(image)

    assert photo_only["classification_loss"] is None
    torch.testing.assert_close(photo_only["grid"], prediction["grid"])
    assert photo_only["indices"].dtype == torch.int64


def test_bad_configuration_and_book_values_are_rejected():
    with pytest.raises(ValueError):
        small_config(grid_hw=(22, 13))

    with pytest.raises(ValueError):
        DeformationCodec(small_config(), torch.full((2, 8, 162), float("nan")))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_training_uses_strict_deterministic_algorithms():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        config = small_config()
        books = torch.randn(2, 8, 162) * 0.01
        model = RGBDeformationTokens(config, books).cuda()
        image = torch.rand(2, 3, 128, 128, device="cuda")
        target = torch.zeros(2, 2, 17, 13, device="cuda")
        output = model(image, target=target)
        loss = output["classification_loss"] + output["grid"].square().mean()
        loss.backward()
        assert torch.isfinite(model.image_encoder[0].weight.grad).all()
    finally:
        torch.use_deterministic_algorithms(previous)
