import numpy as np

from oneshotscan.markers.coded_reference import (
    CODE_CENTERS_RC,
    CodedAnchor,
    coded_reference_origin,
    match_reference_probes,
    outside_reference_regions,
)
from oneshotscan.markers.marker_graph import (
    _IntegerGridComponents,
    _repair_reference_constraints,
)


def reference_fixture():
    row, column = np.meshgrid(np.arange(1, 88), np.arange(1, 60), indexing="ij")
    relative = np.stack((row, column), axis=-1).reshape(-1, 2)
    markers = 24 + 8 * relative[:, ::-1].astype(float)
    anchors = []
    offsets = np.array([[-2, -2], [2, -2], [2, 2], [-2, 2]])

    for identifier, (r, c) in enumerate(CODE_CENTERS_RC):
        corners = 24 + 8 * (np.array([c, r]) + offsets)
        anchors.append(CodedAnchor(identifier, corners))

    keep = outside_reference_regions(markers, anchors)
    return markers[keep], relative[keep], anchors


def candidate_edges(relative, *, fold_gap=False, disconnected=False):
    lookup = {tuple(rc): index for index, rc in enumerate(relative)}
    edges = []

    for index, (row, column) in enumerate(relative):
        for axis, neighbor in (
            (0, (row + 1, column)),
            (1, (row, column + 1)),
        ):
            if neighbor not in lookup:
                continue

            if fold_gap and axis == 0 and row == 82 and column not in {14, 30, 44}:
                continue

            if disconnected and (
                (axis == 0 and row == 44) or (axis == 1 and column == 30)
            ):
                continue

            residual = 0.2

            if fold_gap:
                # Within-sheet links settle each side before the weaker
                # cross-fold bridges are considered by greedy union-find.
                residual = 0.05 if row >= 83 else 0.1

                if axis == 0 and row == 82:
                    residual = 0.3

            edges.append((residual, index, lookup[neighbor], axis, 1))

    if fold_gap:
        # A compressed-fold shortcut is ranked ahead of three correct bridges.
        edges.append((0.0, lookup[(80, 58)], lookup[(84, 58)], 0, 2))

    return edges


def greedy_coordinates(count, edges):
    components = _IntegerGridComponents(count)

    for _, first, second, axis, step in sorted(edges):
        shift = np.zeros(2, dtype=int)
        shift[axis] = step
        components.connect(first, second, shift)

    roots = np.empty(count, dtype=int)
    coordinates = np.empty((count, 2), dtype=int)

    for index in range(count):
        roots[index], coordinates[index] = components.find(index)

    return roots, coordinates


def test_reference_probe_extraction_preserves_nominal_material_indices():
    markers, relative, anchors = reference_fixture()
    matches = match_reference_probes(markers, anchors, (89, 61))

    assert [probe.identifier for probe in matches] == [0, 1, 2, 3]
    assert all(len(probe.marker_indices) == 8 for probe in matches)

    for probe in matches:
        np.testing.assert_array_equal(relative[probe.marker_indices], probe.nominal_rc)


def test_constrained_repair_resolves_a_bad_fold_bridge_and_improves_geometry():
    markers, relative, anchors = reference_fixture()
    edges = candidate_edges(relative, fold_gap=True)
    roots, coordinates = greedy_coordinates(len(markers), edges)
    origin, _ = coded_reference_origin(markers, coordinates, anchors, (89, 61))

    assert origin is None

    repaired_roots, repaired, report = _repair_reference_constraints(
        markers, edges, roots, coordinates, anchors, (89, 61)
    )
    origin, proof = coded_reference_origin(markers, repaired, anchors, (89, 61))

    assert report["repaired_components"] == 1
    assert proof["verified"]
    assert len(np.unique(repaired_roots)) == 1
    assert all(
        component["candidate_geometric_edge_weight"]
        > component["baseline_geometric_edge_weight"]
        for component in report["components"]
        if component["repaired"]
    )
    np.testing.assert_array_equal(repaired + np.asarray(origin), relative)


def test_misplaced_code_cannot_force_a_seam_into_coherent_observed_geometry():
    markers, relative, anchors = reference_fixture()
    corrupted = [CodedAnchor(0, anchors[0].corners_xy + [0, 8]), *anchors[1:]]
    edges = candidate_edges(relative)
    lookup = {tuple(rc): index for index, rc in enumerate(relative)}
    edges.append((0.4, lookup[(80, 58)], lookup[(84, 58)], 0, 2))
    roots, coordinates = greedy_coordinates(len(markers), edges)
    repaired_roots, repaired, report = _repair_reference_constraints(
        markers, edges, roots, coordinates, corrupted, (89, 61)
    )
    origin, proof = coded_reference_origin(markers, repaired, corrupted, (89, 61))

    assert report["repaired_components"] == 0
    assert origin is None
    assert not proof["verified"]
    np.testing.assert_array_equal(repaired_roots, roots)
    np.testing.assert_array_equal(repaired, coordinates)


def test_virtual_anchor_root_never_connects_physical_one_code_islands():
    markers, relative, anchors = reference_fixture()
    edges = candidate_edges(relative, fold_gap=True, disconnected=True)
    roots, coordinates = greedy_coordinates(len(markers), edges)
    repaired_roots, repaired, report = _repair_reference_constraints(
        markers, edges, roots, coordinates, anchors, (89, 61)
    )

    assert len(np.unique(roots)) == 4
    assert report["repaired_components"] == 0
    assert all(
        component["candidate_reference_verified_markers"] == 0
        for component in report["components"]
    )
    np.testing.assert_array_equal(repaired_roots, roots)
    np.testing.assert_array_equal(repaired, coordinates)


def test_repair_requires_two_codes_and_preserves_previously_verified_components():
    markers, relative, anchors = reference_fixture()
    bad_edges = candidate_edges(relative, fold_gap=True)
    roots, coordinates = greedy_coordinates(len(markers), bad_edges)
    single_roots, single, report = _repair_reference_constraints(
        markers, bad_edges, roots, coordinates, anchors[:1], (89, 61)
    )

    assert report["repaired_components"] == 0
    np.testing.assert_array_equal(single_roots, roots)
    np.testing.assert_array_equal(single, coordinates)

    good_edges = candidate_edges(relative)
    roots, coordinates = greedy_coordinates(len(markers), good_edges)
    stable_roots, stable, report = _repair_reference_constraints(
        markers, good_edges, roots, coordinates, anchors, (89, 61)
    )

    assert report["repaired_components"] == 0
    assert report["components"] == []
    np.testing.assert_array_equal(stable_roots, roots)
    np.testing.assert_array_equal(stable, coordinates)


def test_refinement_passes_the_explicit_constraint_flag(monkeypatch):
    from types import SimpleNamespace

    import oneshotscan.markers.quality as quality
    from oneshotscan.geometry.grid import GridSpec

    received = {}

    def graph_spy(*args, **kwargs):
        received.update(kwargs)
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr(quality, "match_marker_grid", graph_spy)
    prediction = {
        "xy": np.array([[5, 5], [25, 5], [5, 25], [25, 25]], dtype=float),
        "neighbors_px": np.tile([20, 0, 0, 20], (4, 1)),
    }
    quality.refine_uv_prediction(
        np.zeros((32, 32, 3), dtype=np.float32),
        prediction,
        GridSpec(2, 2),
        np.array([2, 4]),
        np.array([2, 4]),
        prediction_hw=(32, 32),
        reference_mode="coded",
        constrain_references=True,
    )

    assert received["constrain_references"] is True


def test_constraint_cli_is_explicit_and_non_coded_use_is_rejected():
    import pytest

    from oneshotscan.cli import parser
    from oneshotscan.geometry.grid import GridSpec
    from oneshotscan.markers.quality import refine_uv_prediction

    quality = parser().parse_args(
        [
            "uvdoc-quality",
            "--checkpoint",
            "unused",
            "--manifest",
            "unused",
            "--raw",
            "unused",
            "--output",
            "unused",
            "--reference-mode",
            "coded",
            "--constrain-references",
        ]
    )
    inference = parser().parse_args(
        [
            "infer-uvdoc",
            "--checkpoint",
            "unused",
            "--image",
            "unused",
            "--source",
            "unused",
            "--output",
            "unused",
            "--reference-mode",
            "coded",
            "--constrain-references",
            "--canonical-orientation",
        ]
    )

    assert quality.constrain_references
    assert inference.constrain_references

    with pytest.raises(ValueError, match="pixel-decoded coded"):
        refine_uv_prediction(
            np.zeros((32, 32, 3)),
            {},
            GridSpec(2, 2),
            np.array([2, 4]),
            np.array([2, 4]),
            prediction_hw=(32, 32),
            constrain_references=True,
        )
