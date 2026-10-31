"""Shared initialization, geometry-only outputs, gradients and checkpoint replay."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.appearance_invariant_map import (
    AppearanceInvariantMap,
    AppearanceMapConfig,
    appearance_checkpoint,
    load_appearance_map,
    state_fingerprint,
)
from oneshotscan.geometry.appearance_training import pair_loss, scheduled_indices


def small_model():
    return AppearanceInvariantMap(
        AppearanceMapConfig(input_edge=128, grid_rows=13, grid_cols=9, base_channels=16)
    )


def test_same_seed_initializes_all_experiment_arms_identically():
    fingerprints = []

    for _ in range(3):
        torch.manual_seed(10403)
        fingerprints.append(state_fingerprint(small_model()))

    assert len(set(fingerprints)) == 1


def test_initial_model_preserves_complete_material_domain_and_predicts_no_rgb():
    model = small_model().eval()
    pixels = torch.rand(2, 3, 128, 128)
    grid, log_aspect = model(pixels)
    assert grid.shape == (2, 2, 13, 9)
    assert log_aspect.shape == (2,)
    torch.testing.assert_close(
        grid, model.reference_chart.expand_as(grid), atol=0, rtol=0
    )
    torch.testing.assert_close(log_aspect, torch.zeros(2), atol=0, rtol=0)


def test_supervision_and_consistency_have_finite_gradients():
    predicted = torch.rand(4, 2, 13, 9, requires_grad=True)
    aspect = torch.rand(4, requires_grad=True)
    target = torch.rand(2, 2, 13, 9)
    target_aspect = torch.rand(2)
    ordinary, _, _ = pair_loss(
        predicted, aspect, target, target_aspect, edge=128, consistency=0
    )
    invariant, terms, errors = pair_loss(
        predicted, aspect, target, target_aspect, edge=128, consistency=0.5
    )
    assert invariant > ordinary
    assert errors.shape == (2, 2, 13, 9)
    assert terms["pair_disagreement_analysis_px"] > 0
    invariant.backward()
    assert torch.isfinite(predicted.grad).all()
    assert torch.isfinite(aspect.grad).all()


def test_network_gradients_reach_encoder_after_head_activation():
    model = small_model()
    torch.nn.init.normal_(model.coordinate_head.weight, std=0.002)
    torch.nn.init.normal_(model.aspect_head[-1].weight, std=0.002)
    pixels = torch.rand(2, 3, 128, 128, requires_grad=True)
    grid, aspect = model(pixels)
    (grid.square().mean() + aspect.square().mean()).backward()
    assert torch.isfinite(pixels.grad).all()
    assert pixels.grad.abs().sum() > 0
    assert model.encoder[1].features[0].weight.grad.abs().sum() > 0


def test_checkpoint_and_trace_replay_geometry_contract(tmp_path):
    torch.manual_seed(37)
    model = small_model().eval()
    torch.nn.init.normal_(model.coordinate_head.weight, std=0.002)
    pixels = torch.rand(1, 3, 128, 128)
    identity = {"arm": "paired-invariance", "pretrained_weights": False}
    path = tmp_path / "model.pt"
    torch.save(appearance_checkpoint(model, identity, step=3), path)
    loaded, observed = load_appearance_map(path)
    assert observed == identity

    with torch.no_grad():
        reference = model(pixels)
        restored = loaded(pixels)
        traced = torch.jit.trace(model, pixels)(pixels)

    for expected, reloaded, exported in zip(reference, restored, traced, strict=True):
        torch.testing.assert_close(reloaded, expected, atol=0, rtol=0)
        torch.testing.assert_close(exported, expected, atol=1e-6, rtol=1e-6)


def test_capture_schedule_is_seeded_exhaustive_and_arm_independent():
    indices = list(range(12))
    selected = [
        index
        for step in range(1, 7)
        for index in scheduled_indices(indices, step, 2, 109)
    ]
    assert sorted(selected) == indices
    assert scheduled_indices(indices, 9, 2, 109) == scheduled_indices(
        indices, 9, 2, 109
    )
    assert scheduled_indices(indices, 9, 2, 109) != scheduled_indices(
        indices, 9, 2, 110
    )


@pytest.mark.parametrize(
    "configuration",
    [
        {"input_edge": 127},
        {"grid_rows": 12},
        {"base_channels": 17},
    ],
)
def test_invalid_dimensions_are_rejected(configuration):
    with pytest.raises(ValueError, match="dimensions"):
        AppearanceMapConfig(**configuration)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_deterministic_cuda_backward_for_shared_fresh_model():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    results = []

    try:
        for _ in range(2):
            torch.manual_seed(47)
            model = small_model().cuda()
            pixels = torch.rand(2, 3, 128, 128, device="cuda")
            grid, aspect = model(pixels)
            loss = grid.square().mean() + aspect.square().mean()
            loss.backward()
            results.append(model.coordinate_head.weight.grad.detach().cpu().numpy())

        np.testing.assert_array_equal(results[0], results[1])
        assert np.isfinite(results[0]).all()
        assert np.abs(results[0]).sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
