"""Compare hard inference and its bounds with exhaustive finite problems."""

from itertools import product

import numpy as np
import pytest

from oneshotscan.geometry.joint_discrete_map import (
    decode_candidate_map,
    grid_edges,
    joint_grid_map,
    labeling_energy,
    tree_map,
)


def exhaustive(unary, edges, pairwise):
    candidates = []

    for assignment in product(range(unary.shape[1]), repeat=len(unary)):
        labels = np.array(assignment)
        energy = labeling_energy(unary, edges, pairwise, labels)
        candidates.append((energy, labels))

    return min(candidates, key=lambda item: item[0])


@pytest.mark.parametrize("seed", range(8))
def test_tree_messages_match_exhaustive_asymmetric_costs(seed):
    rng = np.random.default_rng(seed)
    unary = rng.normal(size=(5, 3))
    edges = np.array([[2, 0], [1, 0], [1, 3], [4, 1]])
    pairwise = rng.normal(size=(4, 3, 3))
    labels, energy = tree_map(unary, edges, pairwise)
    exact, _ = exhaustive(unary, edges, pairwise)
    np.testing.assert_allclose(energy, exact, atol=1e-12)
    np.testing.assert_allclose(energy, labeling_energy(unary, edges, pairwise, labels))


@pytest.mark.parametrize("seed", range(8))
def test_grid_dual_is_a_lower_bound_on_the_true_optimum(seed):
    rng = np.random.default_rng(seed + 300)
    grid_hw = (2, 3)
    edges = grid_edges(grid_hw)
    unary = rng.normal(size=(6, 2))
    pairwise = rng.normal(size=(len(edges), 2, 2))
    exact, _ = exhaustive(unary, edges, pairwise)
    result = joint_grid_map(unary, pairwise, grid_hw, iterations=60, step_size=0.3)
    assert result.lower_bound <= exact + 1e-10
    assert result.energy >= exact - 1e-10
    assert result.energy <= result.independent_energy + 1e-10
    np.testing.assert_allclose(
        result.gap, result.energy - result.lower_bound, atol=1e-12
    )

    if result.optimal_for_supplied_costs:
        np.testing.assert_allclose(result.energy, exact, atol=1e-8)


def test_joint_selection_keeps_one_mode_instead_of_averaging_modes():
    grid_hw = (3, 3)
    edges = grid_edges(grid_hw)
    unary = np.zeros((9, 2))
    unary[np.arange(9), np.arange(9) % 2] = -1
    pairwise = np.tile(np.array([[0, 4], [4, 0]]), (len(edges), 1, 1))
    result = joint_grid_map(unary, pairwise, grid_hw)
    assert np.unique(result.labels).size == 1
    assert result.energy < result.independent_energy
    assert result.optimal_for_supplied_costs
    candidates = np.zeros((9, 2, 2))
    candidates[:, 0] = [0.1, 0.2]
    candidates[:, 1] = [0.8, 0.9]
    selected = decode_candidate_map(result.labels, candidates)
    np.testing.assert_array_equal(selected, candidates[:, result.labels[0]])
    assert not np.allclose(selected, candidates.mean(axis=1))


@pytest.mark.parametrize("grid_hw", [(1, 1), (1, 4), (4, 1)])
def test_degenerate_grid_dimensions_still_define_valid_trees(grid_hw):
    edges = grid_edges(grid_hw)
    unary = np.arange(np.prod(grid_hw) * 3, dtype=float).reshape(-1, 3)
    pairwise = np.zeros((len(edges), 3, 3))
    result = joint_grid_map(unary, pairwise, grid_hw)
    np.testing.assert_array_equal(result.labels, 0)
    assert result.optimal_for_supplied_costs


def test_joint_inference_is_deterministic():
    rng = np.random.default_rng(71)
    unary = rng.normal(size=(9, 3))
    pairwise = rng.normal(size=(len(grid_edges((3, 3))), 3, 3))
    first = joint_grid_map(unary, pairwise, (3, 3), iterations=25)
    second = joint_grid_map(unary, pairwise, (3, 3), iterations=25)
    np.testing.assert_array_equal(first.labels, second.labels)
    assert first.energy == second.energy
    assert first.lower_bound == second.lower_bound


@pytest.mark.parametrize(
    "edges",
    [
        np.array([[0, 0]]),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, 3]]),
        np.array([[0.0, 1.0]]),
    ],
)
def test_invalid_graphs_are_rejected(edges):
    with pytest.raises(ValueError):
        tree_map(np.zeros((3, 2)), edges, np.zeros((len(edges), 2, 2)))


def test_tree_rejects_disconnected_cycle():
    edges = np.array([[0, 1], [1, 2], [2, 0]])

    with pytest.raises(ValueError):
        tree_map(np.zeros((4, 2)), edges, np.zeros((3, 2, 2)))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_costs_cannot_receive_an_energy_certificate(invalid):
    unary = np.array([[invalid, 1]])

    with pytest.raises(ValueError):
        joint_grid_map(unary, np.empty((0, 2, 2)), (1, 1))


@pytest.mark.parametrize("labels", [np.array([2]), np.array([-1]), np.array([0.0])])
def test_decoding_rejects_invalid_labels(labels):
    with pytest.raises(ValueError):
        decode_candidate_map(labels, np.zeros((1, 2, 2)))


def test_decoding_does_not_mutate_or_alias_candidates():
    candidates = np.arange(8, dtype=float).reshape(2, 2, 2)
    before = candidates.copy()
    decoded = decode_candidate_map(np.array([0, 1]), candidates)
    decoded[:] = -1
    np.testing.assert_array_equal(candidates, before)
