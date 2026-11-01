"""Controls for hard joint-label geometry and newly initialized potentials."""

import numpy as np
import pytest
import torch

from oneshotscan.geometry.joint_discrete_map import grid_edges
from oneshotscan.geometry.joint_potentials import (
    JointPotentialConfig,
    JointPotentialModel,
    decode_cells,
    decode_joint,
    quantize_targets,
    retained_candidates,
    training_objective,
)


def small_configuration():
    return JointPotentialConfig(
        grid_hw=(2, 2),
        image_edge=32,
        bins=4,
        candidates=2,
        channels=8,
        hidden=16,
        lower=0,
        upper=1,
    )


def test_training_labels_and_subcells_decode_exact_source_coordinates():
    configuration = small_configuration()
    points = torch.tensor([[[0, 0], [1, 1], [0.53, 0.29], [0.125, 0.875]]])
    labels, offsets = quantize_targets(points, configuration)
    decoded = decode_cells(labels, offsets, configuration)
    torch.testing.assert_close(decoded, points, rtol=0, atol=0)


@pytest.mark.parametrize("value", [-0.001, 1.001, float("nan")])
def test_training_quantization_rejects_unsupported_source_domain(value):
    with pytest.raises(ValueError):
        quantize_targets(torch.tensor([[[value, 0.5]]]), small_configuration())


def test_joint_neighbor_potentials_select_coherent_modes_over_independent_maxima():
    configuration = small_configuration()
    base = torch.tensor(
        [[0.125, 0.125], [0.375, 0.125], [0.125, 0.375], [0.375, 0.375]]
    )
    logits = torch.full((1, 4, 16), -50.0)
    base_labels = (0, 1, 4, 5)
    alternate_labels = (2, 3, 6, 7)

    for node, (base_label, alternate_label) in enumerate(
        zip(base_labels, alternate_labels)
    ):
        logits[0, node, base_label] = 5
        logits[0, node, alternate_label] = 4

    logits[0, 1, alternate_labels[1]] = 5.1
    offsets = torch.zeros(1, 4, 16, 2)
    edges = torch.tensor(grid_edges(configuration.grid_hw))
    displacement = (base[edges[:, 1]] - base[edges[:, 0]])[None]
    prediction = logits, offsets, displacement, torch.zeros(1)
    candidates, _, _, _ = retained_candidates(prediction, configuration)
    assert candidates[0, 1, 0, 0] == 0.875
    maps, _, diagnostics = decode_joint(prediction, configuration)
    np.testing.assert_allclose(maps[0], base.numpy(), rtol=0, atol=1e-12)
    assert diagnostics[0]["selected_non_top_unary_fraction"] == 0.25
    assert diagnostics[0]["gap"] < 1e-8
    assert diagnostics[0]["optimal_for_retained_candidates"] is True


def test_new_potentials_all_have_supervised_gradients_and_finite_outputs():
    torch.manual_seed(81)
    configuration = small_configuration()
    model = JointPotentialModel(configuration)
    image = torch.rand(2, 3, 32, 32)
    targets = torch.rand(2, 4, 2) * 0.8 + 0.1
    prediction = model(image)
    loss, terms = training_objective(prediction, targets, torch.zeros(2), configuration)
    loss.backward()
    assert torch.isfinite(loss)
    assert len(terms) == 4

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    candidates, costs, displacement, aspects = retained_candidates(
        prediction, configuration
    )
    assert candidates.shape == (2, 4, 2, 2)
    assert costs.shape == (2, 4, 2)
    assert displacement.shape == (2, 4, 2)
    assert aspects.shape == (2,)


def test_safe_checkpoint_and_traced_potential_heads_replay(tmp_path):
    model = JointPotentialModel(small_configuration()).eval()
    image = torch.rand(2, 3, 32, 32)
    expected = model(image)
    path = tmp_path / "potentials.pt"
    torch.save(
        {"configuration": model.config.to_dict(), "state_dict": model.state_dict()},
        path,
    )
    saved = torch.load(path, weights_only=True)
    restored = JointPotentialModel(
        JointPotentialConfig(**saved["configuration"])
    ).eval()
    restored.load_state_dict(saved["state_dict"], strict=True)
    traced = torch.jit.trace(restored, image)

    for actual, reference in zip(traced(image), expected):
        torch.testing.assert_close(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_training_potentials_support_strict_determinism():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(83)
        configuration = small_configuration()
        model = JointPotentialModel(configuration).cuda()
        images = torch.rand(2, 3, 32, 32, device="cuda")
        targets = torch.rand(2, 4, 2, device="cuda") * 0.8 + 0.1
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002)
        loss, _ = training_objective(
            model(images), targets, torch.zeros(2, device="cuda"), configuration
        )
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
    finally:
        torch.use_deterministic_algorithms(previous)
