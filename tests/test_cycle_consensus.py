import numpy as np
import pytest

from oneshotscan.markers.cycle_consensus import propose_integer_coordinates
from oneshotscan.markers.marker_graph import _IntegerGridComponents


def sheet_fixture():
    rows, columns = 6, 8
    identifiers = np.arange(rows * columns).reshape(rows, columns)
    row, column = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    truth = np.stack((row, column), axis=-1).reshape(-1, 2)
    edges = []

    for r in range(rows):
        for c in range(columns):
            if c + 1 < columns:
                edges.append((0.05, identifiers[r, c], identifiers[r, c + 1], 1, 1))

            if r + 1 < rows:
                residual = 0.25 if r == 2 else 0.05
                edges.append((residual, identifiers[r, c], identifiers[r + 1, c], 0, 1))

    edges.append((0.0, identifiers[2, 0], identifiers[3, 0], 0, 2))
    components = _IntegerGridComponents(len(truth))

    for _, first, second, axis, step in sorted(edges):
        shift = np.zeros(2, dtype=int)
        shift[axis] = step
        components.connect(first, second, shift)

    baseline = np.array([components.find(index)[1] for index in range(len(truth))])
    return truth, baseline, edges


def test_redundant_physical_edges_correct_a_greedy_fold_shortcut():
    truth, baseline, edges = sheet_fixture()
    initial = baseline - baseline[0]
    assert not np.array_equal(initial, truth)
    candidate, report = propose_integer_coordinates(baseline, edges)

    np.testing.assert_array_equal(candidate - candidate[0], truth)
    assert (
        report["candidate_geometric_edge_weight"]
        > report["baseline_geometric_edge_weight"]
    )
    assert report["changed_nodes"] > 0
    assert report["converged"]
    np.testing.assert_array_equal(baseline - baseline[0], initial)


def test_coherent_grid_is_unchanged_without_reference_or_rounding_side_effects():
    truth, _, edges = sheet_fixture()
    candidate, report = propose_integer_coordinates(truth, edges[:-1])

    np.testing.assert_array_equal(candidate, truth)
    assert report["iterations"] == 0
    assert report["changed_nodes"] == 0
    assert (
        report["candidate_geometric_edge_weight"]
        == report["baseline_geometric_edge_weight"]
    )


def test_disconnected_physical_islands_cannot_be_joined_by_the_solver():
    coordinates = np.array([[0, 0], [0, 1], [10, 10], [10, 11]])
    edges = [(0.1, 0, 1, 1, 1), (0.1, 2, 3, 1, 1)]

    with pytest.raises(ValueError, match="disconnected physical islands"):
        propose_integer_coordinates(coordinates, edges)


def test_invalid_cycle_constraints_fail_before_solving():
    truth, _, edges = sheet_fixture()

    for dtype in (float, np.uint32):
        with pytest.raises(ValueError, match="integer coordinates"):
            propose_integer_coordinates(truth.astype(dtype), edges)

    for edge in ((np.nan, 0, 1, 0, 1), (0.1, 0, 999, 0, 1), (0.1, 0, 1, 3, 1)):
        with pytest.raises(ValueError, match="Invalid geometric"):
            propose_integer_coordinates(truth, [edge])
