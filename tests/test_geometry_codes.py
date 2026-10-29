"""Representation controls for the new discrete-geometry learning experiment."""

from copy import deepcopy

import pytest
import torch

from oneshotscan.geometry.geometry_codes import (
    GeometryCodeAutoencoder,
    ResidualGeometryQuantizer,
    geometry_code_loss,
)


def install_simple_codebooks(device="cpu"):
    quantizer = ResidualGeometryQuantizer(dimensions=2, codes=2, levels=2).to(device)

    with torch.no_grad():
        quantizer.embeddings.copy_(
            torch.tensor(
                [[[0.0, 0.0], [2.0, 0.0]], [[0.0, 0.0], [0.0, 3.0]]], device=device
            )
        )
        quantizer.ema_sums.copy_(quantizer.embeddings)
        quantizer.initialized.fill_(True)

    return quantizer


def geometry_fixture(grid_hw=(33, 25), *, device="cpu"):
    vertical, horizontal = torch.meshgrid(
        torch.linspace(-0.7, 0.7, grid_hw[0], device=device),
        torch.linspace(-0.6, 0.6, grid_hw[1], device=device),
        indexing="ij",
    )
    geometry = torch.stack((horizontal + 0.04 * vertical.square(), vertical))[None]
    return geometry, torch.tensor([0.3], device=device)


def test_untrained_codebook_rejects_evaluation():
    quantizer = ResidualGeometryQuantizer(dimensions=4, codes=8, levels=2).eval()

    with pytest.raises(ValueError, match="trained before evaluation"):
        quantizer(torch.zeros(1, 4, 3, 2))


def test_residual_code_indices_decode_geometry_features_and_straight_through_gradient():
    quantizer = install_simple_codebooks().eval()
    features = torch.tensor([[[[2.05, 0.1]], [[2.9, -0.1]]]], requires_grad=True)
    result = quantizer(features)
    expected = torch.tensor([[[[2.0, 0.0]], [[3.0, 0.0]]]])
    torch.testing.assert_close(result["quantized"], expected)
    torch.testing.assert_close(quantizer.decode_indices(result["indices"]), expected)
    assert result["indices"].shape == (1, 2, 1, 2)
    assert float(result["commitment_loss"]) > 0
    result["quantized"].sum().backward()
    torch.testing.assert_close(features.grad, torch.ones_like(features))
    assert quantizer.embeddings.requires_grad is False
    assert quantizer.embeddings.grad is None


def test_ema_updates_only_during_training_and_state_restores_exactly():
    torch.manual_seed(7403)
    quantizer = ResidualGeometryQuantizer(dimensions=4, codes=8, levels=3)
    features = torch.randn(2, 4, 5, 3)
    result = quantizer(features)
    assert quantizer.initialized.all()
    assert int(quantizer.updates) == 1
    assert torch.isfinite(result["commitment_loss"])
    assert torch.all(result["perplexity"] >= 1)
    assert torch.all(result["perplexity"] <= 8.00001)
    trained = deepcopy(quantizer.state_dict())
    quantizer.eval()
    first = quantizer(features)
    second = quantizer(features)
    torch.testing.assert_close(first["indices"], second["indices"], rtol=0, atol=0)

    for name, value in quantizer.state_dict().items():
        torch.testing.assert_close(value, trained[name], rtol=0, atol=0)

    recovered = ResidualGeometryQuantizer(dimensions=4, codes=8, levels=3).eval()
    recovered.load_state_dict(trained, strict=True)
    replay = recovered(features)
    torch.testing.assert_close(replay["indices"], first["indices"], rtol=0, atol=0)
    torch.testing.assert_close(replay["quantized"], first["quantized"], rtol=0, atol=0)


def test_ema_rare_code_refresh_keeps_buffers_finite():
    quantizer = ResidualGeometryQuantizer(dimensions=4, codes=8, levels=2)
    features = torch.randn(2, 4, 5, 3)
    quantizer(features)

    with torch.no_grad():
        quantizer.updates.fill_(99)
        quantizer.ema_counts[:, 2:].fill_(0)
        quantizer.ema_sums[:, 2:].zero_()

    result = quantizer(features + 0.1)
    assert int(quantizer.updates) == 100
    assert torch.isfinite(quantizer.embeddings).all()
    assert torch.isfinite(result["commitment_loss"])
    assert torch.all(quantizer.ema_counts > 0)


@pytest.mark.parametrize(
    "options",
    [
        {"dimensions": 0},
        {"codes": 0},
        {"levels": 0},
        {"decay": 1},
        {"decay": -0.1},
        {"commitment": float("nan")},
        {"commitment": -1},
    ],
)
def test_invalid_quantizer_configuration_is_rejected(options):
    with pytest.raises(ValueError, match="EMA settings"):
        ResidualGeometryQuantizer(**options)


def test_invalid_features_and_indices_are_rejected():
    quantizer = install_simple_codebooks().eval()

    for invalid in (torch.zeros(1, 3, 2, 2), torch.full((1, 2, 2, 2), float("nan"))):
        with pytest.raises(ValueError, match="geometry features"):
            quantizer(invalid)

    for invalid in (
        torch.zeros(1, 2, 2, 2),
        torch.zeros(1, 1, 2, 2, dtype=torch.long),
        torch.full((1, 2, 2, 2), 2, dtype=torch.long),
        torch.full((1, 2, 2, 2), -1, dtype=torch.long),
    ):
        with pytest.raises(ValueError, match="BLHW indices"):
            quantizer.decode_indices(invalid)


def test_geometry_autoencoder_backpropagates_and_code_indices_replay_decoder():
    torch.manual_seed(7409)
    model = GeometryCodeAutoencoder(grid_hw=(33, 25), dimensions=16, codes=16, levels=2)
    geometry, aspect = geometry_fixture()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.geometry_head.weight.detach().clone()
    result = model(geometry, aspect)
    losses = geometry_code_loss(result, geometry, aspect)
    assert result["geometry"].shape == geometry.shape
    assert result["indices"].shape == (1, 2, 5, 4)
    assert result["log_aspect"].shape == (1,)
    losses["loss"].backward()
    assert model.geometry_head.weight.grad is not None
    assert torch.isfinite(model.geometry_head.weight.grad).all()
    optimizer.step()
    assert not torch.equal(model.geometry_head.weight, before)
    model.eval()

    with torch.no_grad():
        result = model(geometry, aspect)
        replay = model.decode_indices(result["indices"])

    torch.testing.assert_close(
        replay["geometry"], result["geometry"], rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        replay["log_aspect"], result["log_aspect"], rtol=1e-5, atol=1e-6
    )


def test_continuous_representation_control_requires_no_fitted_codebook():
    model = GeometryCodeAutoencoder(
        grid_hw=(33, 25), dimensions=16, codes=16, levels=2
    ).eval()
    geometry, aspect = geometry_fixture()
    result = model(geometry, aspect, quantized=False)
    assert float(result["commitment_loss"]) == 0
    assert "indices" not in result
    assert not model.quantizer.initialized.any()
    assert result["geometry"].shape == geometry.shape


def test_reconstruction_loss_preserves_target_derivatives_without_orientation_prior():
    geometry, aspect = geometry_fixture(grid_hw=(9, 9))
    geometry = geometry.flip(-1)
    prediction = {
        "geometry": geometry.clone(),
        "log_aspect": aspect.clone(),
        "commitment_loss": torch.tensor(0.0),
    }
    result = geometry_code_loss(prediction, geometry, aspect)
    assert float(result["loss"]) == 0


def test_coordinate_loss_weights_all_page_sides_without_cropping():
    target = torch.zeros(1, 2, 9, 9)
    aspect = torch.zeros(1)
    interior = torch.zeros_like(target)
    boundary = torch.zeros_like(target)
    interior[0, 0, 3, 3] = 1
    boundary[0, 0, 0, 3] = 1

    def coordinate_loss(actual):
        prediction = {
            "geometry": actual,
            "log_aspect": aspect,
            "commitment_loss": torch.tensor(0.0),
        }
        return geometry_code_loss(prediction, target, aspect)["coordinate_l1"]

    assert float(coordinate_loss(boundary)) == pytest.approx(
        float(coordinate_loss(interior)) * 4
    )


@pytest.mark.parametrize("grid_hw", [(8, 9), (9,), (9, 2)])
def test_invalid_geometry_lattice_is_rejected(grid_hw):
    with pytest.raises(ValueError, match="lattice"):
        GeometryCodeAutoencoder(grid_hw=grid_hw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_geometry_code_quantization_and_reconstruction_on_cuda():
    model = GeometryCodeAutoencoder(
        grid_hw=(33, 25), dimensions=16, codes=16, levels=2
    ).cuda()
    geometry, aspect = geometry_fixture(device="cuda")
    result = model(geometry, aspect)
    loss = geometry_code_loss(result, geometry, aspect)["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.geometry_head.weight.grad).all()
    model.eval()

    with torch.no_grad():
        result = model(geometry, aspect)
        replay = model.decode_indices(result["indices"])

    torch.testing.assert_close(
        replay["geometry"], result["geometry"], rtol=1e-5, atol=1e-6
    )
