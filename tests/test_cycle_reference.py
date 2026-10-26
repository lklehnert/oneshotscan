import numpy as np
import pytest

from oneshotscan.markers.coded_reference import CodedAnchor, coded_reference_origin
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.marker_graph import (
    _optimize_cycle_components,
    match_marker_grid,
)
from test_reference_constraints import (
    candidate_edges,
    greedy_coordinates,
    reference_fixture,
)


def local_count_slip_fixture():
    markers, truth, anchors = reference_fixture()
    patch = (
        (truth[:, 0] >= 35)
        & (truth[:, 0] <= 45)
        & (truth[:, 1] >= 25)
        & (truth[:, 1] <= 35)
    )
    edges = []

    for _, first, second, axis, step in candidate_edges(truth):
        residual = (
            0.3 if patch[first] != patch[second] else (0.05 if patch[first] else 0.1)
        )
        edges.append((residual, first, second, axis, step))

    lookup = {tuple(rc): index for index, rc in enumerate(truth)}
    edges.append((0.0, lookup[(34, 30)], lookup[(35, 30)], 0, 2))
    roots, initial = greedy_coordinates(len(markers), edges)
    return markers, truth, anchors, edges, roots, initial


def test_cycle_proposal_needs_better_edges_and_the_original_reference_proof():
    markers, truth, anchors, edges, roots, initial = local_count_slip_fixture()
    candidate, report = _optimize_cycle_components(
        markers, edges, roots, initial, anchors, (89, 61)
    )
    origin, proof = coded_reference_origin(markers, candidate, anchors, (89, 61))

    assert report["optimized_components"] == 1
    assert proof["verified"]
    assert report["physical_components_joined"] is False
    np.testing.assert_array_equal(candidate + np.asarray(origin), truth)

    for component in report["components"]:
        if component["accepted"]:
            assert component["candidate_reference_verified"]
            assert (
                component["candidate_geometric_edge_weight"]
                > component["baseline_geometric_edge_weight"]
            )


def test_equal_edge_agreement_cannot_move_an_independently_verified_grid(monkeypatch):
    import oneshotscan.markers.cycle_consensus as cycle

    markers, truth, anchors = reference_fixture()
    edges = candidate_edges(truth)
    roots, initial = greedy_coordinates(len(markers), edges)

    def tied_proposal(coordinates, edges):
        return coordinates + 1, {
            "baseline_geometric_edge_weight": 10.0,
            "candidate_geometric_edge_weight": 10.0,
            "changed_nodes": len(coordinates),
        }

    monkeypatch.setattr(cycle, "propose_integer_coordinates", tied_proposal)
    candidate, report = _optimize_cycle_components(
        markers, edges, roots, initial, anchors, (89, 61)
    )

    assert report["optimized_components"] == 0
    assert report["components"][0]["candidate_reference_verified"]
    np.testing.assert_array_equal(candidate, initial)


def test_misplaced_observed_code_and_single_code_still_fail_closed():
    markers, _, anchors, edges, roots, initial = local_count_slip_fixture()
    corrupted = [CodedAnchor(0, anchors[0].corners_xy + [0, 8]), *anchors[1:]]

    for references in (corrupted, anchors[:1]):
        candidate, report = _optimize_cycle_components(
            markers, edges, roots, initial, references, (89, 61)
        )

        assert report["optimized_components"] == 0
        np.testing.assert_array_equal(candidate, initial)


def test_physical_one_code_islands_are_never_joined_or_newly_referenced():
    markers, truth, anchors = reference_fixture()
    edges = candidate_edges(truth, fold_gap=True, disconnected=True)
    roots, initial = greedy_coordinates(len(markers), edges)
    original_roots = roots.copy()
    candidate, report = _optimize_cycle_components(
        markers, edges, roots, initial, anchors, (89, 61)
    )

    assert len(np.unique(roots)) == 4
    assert report["optimized_components"] == 0
    np.testing.assert_array_equal(candidate, initial)
    np.testing.assert_array_equal(roots, original_roots)


def test_ambiguous_global_fold_proposal_is_not_forced_past_the_proof():
    markers, truth, anchors = reference_fixture()
    edges = candidate_edges(truth, fold_gap=True)
    roots, initial = greedy_coordinates(len(markers), edges)
    candidate, report = _optimize_cycle_components(
        markers, edges, roots, initial, anchors, (89, 61)
    )

    assert report["optimized_components"] == 0
    assert not report["components"][0]["candidate_reference_verified"]
    np.testing.assert_array_equal(candidate, initial)


def test_refinement_passes_cycle_option_and_rejects_contour_use(monkeypatch):
    from types import SimpleNamespace

    import oneshotscan.markers.quality as quality

    received = {}

    def graph_spy(*args, **kwargs):
        received.update(kwargs)
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr(quality, "match_marker_grid", graph_spy)
    prediction = {
        "xy": np.array([[5, 5], [25, 5], [5, 25], [25, 25]], dtype=float),
        "neighbors_px": np.tile([20, 0, 0, 20], (4, 1)),
    }
    arguments = (
        np.zeros((32, 32, 3), dtype=np.float32),
        prediction,
        GridSpec(2, 2),
        np.array([2, 4]),
        np.array([2, 4]),
    )
    quality.refine_uv_prediction(
        *arguments,
        prediction_hw=(32, 32),
        reference_mode="coded",
        optimize_cycles=True,
    )

    assert received["optimize_cycles"] is True

    with pytest.raises(ValueError, match="pixel-decoded coded references"):
        quality.refine_uv_prediction(
            *arguments,
            prediction_hw=(32, 32),
            reference_mode="contour",
            optimize_cycles=True,
        )


def test_non_coded_cycle_optimization_is_rejected_even_without_markers():
    with pytest.raises(ValueError, match="independent coded references"):
        match_marker_grid(
            np.empty((0, 2)),
            np.empty(0),
            np.array([[5, 5], [10, 5], [5, 10], [10, 10]]),
            GridSpec(2, 2),
            np.array([1, 7]),
            np.array([1, 5]),
            (89, 61),
            optimize_cycles=True,
        )
