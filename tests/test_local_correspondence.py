"""Local heatmap refinement, supervision and shared checkpoint contracts."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from oneshotscan.geometry.dense_map import (
    DenseBackwardUNet,
    DenseMapConfig,
    load_dense_checkpoint,
)
from oneshotscan.geometry.local_correspondence import (
    LocalCorrespondenceConfig,
    LocalCorrespondenceMap,
    candidate_logits,
    chunked_candidate_logits,
    correspondence_supervision,
    sample_candidates,
)
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    save_geometry_checkpoint,
)


def small_model():
    torch.manual_seed(71)
    coarse = DenseBackwardUNet(
        DenseMapConfig(input_size=128, grid_rows=9, grid_cols=7, base_channels=16)
    )

    with torch.no_grad():
        for parameter in coarse.parameters():
            parameter.uniform_(-0.02, 0.02)

    config = LocalCorrespondenceConfig(
        input_size=128,
        grid_rows=17,
        grid_cols=13,
        base_channels=16,
        radius=2,
        search_steps_px=(4.0, 2.0),
        candidate_chunk_size=64,
    )
    return LocalCorrespondenceMap(coarse, config)


def test_search_step_metadata_uses_input_pixel_units():
    model = small_model()
    description = model.describe_mapping()

    assert description["search_steps_input_px"] == [4.0, 2.0]
    assert "search_steps_encoder_px" not in description


@pytest.mark.parametrize(
    "changes",
    [
        {"input_size": True},
        {"input_size": 127},
        {"grid_rows": 2},
        {"base_channels": 8},
        {"radius": False},
        {"radius": 0},
        {"search_steps_px": ()},
        {"search_steps_px": (2, 4)},
        {"search_steps_px": (float("nan"),)},
        {"search_steps_px": (True,)},
        {"target_sigma_steps": 0},
        {"target_sigma_steps": float("inf")},
        {"candidate_chunk_size": False},
        {"candidate_chunk_size": 0},
        {"candidate_chunk_size": 8193},
    ],
)
def test_invalid_configuration(changes):
    with pytest.raises(ValueError, match="configuration"):
        replace(LocalCorrespondenceConfig(), **changes)


def test_zero_query_preserves_nonidentity_coarse_map():
    model = small_model().eval()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)

    with torch.no_grad():
        coarse_xy, coarse_shape = model.coarse(rgb, mask)
        expected = F.interpolate(
            torch.cat((coarse_xy, coarse_shape), dim=1),
            size=model.config.grid_hw,
            mode="bilinear",
            align_corners=True,
        )
        stages, distributions = model.training_predictions_with_distributions(rgb, mask)

    assert len(stages) == len(distributions) == 2
    assert not torch.allclose(expected[:, :2], model.material, atol=1e-5)

    for field in stages:
        torch.testing.assert_close(field, expected, rtol=0, atol=1e-7)

    for logits, locations in distributions:
        assert logits.shape == (2, 17 * 13, 25)
        assert locations.shape == (2, 17 * 13, 25, 2)
        assert torch.isfinite(logits).all()

    model.train()
    assert model.training
    assert not model.coarse.training
    assert all(not parameter.requires_grad for parameter in model.coarse.parameters())


def test_candidate_lookup_bounds_features_without_changing_coordinates():
    source = torch.arange(16.0).reshape(1, 1, 4, 4)
    locations = torch.tensor([[[[-0.5, -0.5], [0.5, 0.5], [1.5, 1.5]]]])
    original = locations.clone()
    values = sample_candidates(source, locations)

    torch.testing.assert_close(values.flatten(), torch.tensor([0.0, 7.5, 15.0]))
    torch.testing.assert_close(locations, original)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA runtime required"
            ),
        ),
    ],
)
def test_chunking_preserves_logits_and_both_feature_gradients(device):
    torch.manual_seed(73)
    features = torch.randn(2, 8, 9, 7, device=device, requires_grad=True)
    queries = torch.randn(2, 29, 8, device=device, requires_grad=True)
    locations = torch.rand(2, 29, 9, 2, device=device) * 1.2 - 0.1
    weights = torch.randn(2, 29, 9, device=device)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        expected = candidate_logits(features, queries, locations)
        expected_gradients = torch.autograd.grad(
            (expected * weights).sum(), (features, queries)
        )
        actual = chunked_candidate_logits(features, queries, locations, chunk_size=7)
        actual_gradients = torch.autograd.grad(
            (actual * weights).sum(), (features, queries)
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

        for actual_gradient, expected_gradient in zip(
            actual_gradients, expected_gradients, strict=True
        ):
            torch.testing.assert_close(
                actual_gradient, expected_gradient, rtol=1e-5, atol=1e-5
            )

    finally:
        torch.use_deterministic_algorithms(previous)


def test_targets_outside_search_are_supervised_and_reported():
    config = LocalCorrespondenceConfig(input_size=128, radius=1, search_steps_px=(8.0,))
    logits = torch.zeros(1, 1, 3, requires_grad=True)
    locations = torch.tensor([[[[0.1, 0.1], [0.15, 0.15], [0.2, 0.2]]]])
    target = torch.tensor([[[[0.8]], [[0.8]]]])
    loss, components = correspondence_supervision([(logits, locations)], target, config)
    loss.backward()

    assert torch.isfinite(loss)
    assert components["first_window_target_coverage"].item() == 0
    assert components["last_window_target_coverage"].item() == 0
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, -1] < 0
    assert logits.grad[0, 0, 0] > 0

    with pytest.raises(ValueError, match="requires predicted distributions"):
        correspondence_supervision([], target, config)


def test_optimizer_reaches_query_and_source_but_never_coarse():
    model = small_model().train()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.ones(2, 1, 128, 128)
    coarse_before = {
        name: value.clone() for name, value in model.coarse.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.001,
    )

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        stages, distributions = model.training_predictions_with_distributions(rgb, mask)
        target = model.material.expand(2, -1, -1, -1) + 0.02
        likelihood, _ = correspondence_supervision(distributions, target, model.config)
        position = sum((stage[:, :2] - target).square().mean() for stage in stages)
        loss = likelihood + position
        loss.backward()
        assert torch.isfinite(loss)
        assert model.query.weight.grad.abs().sum() > 0
        optimizer.step()

    source_gradients = [
        parameter.grad
        for parameter in model.source_encoder.parameters()
        if parameter.grad is not None
    ]
    assert source_gradients
    assert sum(gradient.abs().sum() for gradient in source_gradients) > 0
    assert all(parameter.grad is None for parameter in model.coarse.parameters())

    for name, value in model.coarse.state_dict().items():
        torch.testing.assert_close(value, coarse_before[name], rtol=0, atol=0)


def test_shared_checkpoint_round_trip_and_factory(tmp_path):
    model = small_model().eval()
    checkpoint = tmp_path / "local.pt"
    metadata = {"input_contract": "ordinary unmarked RGB", "trial": "local-heatmaps"}
    save_geometry_checkpoint(checkpoint, model, metadata)
    restored, restored_metadata = load_dense_checkpoint(checkpoint)
    rgb = torch.rand(1, 3, 128, 128)
    mask = torch.ones(1, 1, 128, 128)

    assert type(restored) is LocalCorrespondenceMap
    assert restored_metadata == metadata
    assert restored.config == model.config
    assert not restored.training

    with torch.no_grad():
        expected = model(rgb, mask)
        actual = restored(rgb, mask)

    for original, recovered in zip(expected, actual):
        torch.testing.assert_close(original, recovered, rtol=0, atol=0)

    coarse_checkpoint = tmp_path / "coarse.pt"
    save_geometry_checkpoint(coarse_checkpoint, model.coarse, {})
    constructed = create_geometry_model(
        "local-correspondence",
        input_size=128,
        dense_channels=16,
        coarse_checkpoint=coarse_checkpoint,
    )
    assert type(constructed) is LocalCorrespondenceMap
    assert constructed.coarse.config == model.coarse.config
    assert constructed.config.input_size == 128
    assert constructed.describe_mapping()["learned_rgb_output"] is False


def test_input_and_coarse_contracts_are_checked():
    model = small_model()

    with pytest.raises(ValueError, match="configured RGB"):
        model(torch.rand(1, 3, 64, 64), torch.ones(1, 1, 64, 64))

    with pytest.raises(ValueError, match="configured RGB"):
        model(torch.rand(1, 3, 128, 128), torch.ones(1, 128, 128))

    with pytest.raises(ValueError, match="backward spatial U-Net"):
        LocalCorrespondenceMap(nn.Identity())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_two_deterministic_cuda_optimizer_steps():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = small_model().cuda().train()
        rgb = torch.rand(2, 3, 128, 128, device="cuda")
        mask = torch.ones(2, 1, 128, 128, device="cuda")
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=0.001,
        )

        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            stages, distributions = model.training_predictions_with_distributions(
                rgb, mask
            )
            target = model.material.expand(2, -1, -1, -1) + 0.01
            loss, _ = correspondence_supervision(distributions, target, model.config)
            loss = loss + (stages[-1][:, :2] - target).square().mean()
            loss.backward()
            optimizer.step()
            assert torch.isfinite(loss)

    finally:
        torch.use_deterministic_algorithms(previous)
