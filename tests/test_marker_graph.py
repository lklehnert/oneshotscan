import numpy as np
import pytest

from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.marker_graph import detect_uv_centroids, match_marker_grid


def fixture():
    row, column = np.meshgrid(np.arange(9), np.arange(7), indexing="ij")
    markers = np.stack((30 + column * 12, 20 + row * 12), axis=-1).reshape(-1, 2)
    selected_rows = np.array([1, 4, 7])
    selected_columns = np.array([1, 3, 5])
    coarse = markers.reshape(9, 7, 2)[np.ix_(selected_rows, selected_columns)].reshape(
        -1, 2
    )
    return markers.astype(float), selected_rows, selected_columns, coarse.astype(float)


def test_integer_grid_consensus_corrects_an_adjacent_dot_anchor_error():
    markers, rows, columns, truth = fixture()
    coarse = truth.copy()
    coarse[4, 1] += 12
    result = match_marker_grid(
        markers, np.ones(len(markers)), coarse, GridSpec(3, 3), rows, columns, (9, 7)
    )

    np.testing.assert_allclose(result.xy, truth)
    assert (result.confidence > 0).all()
    assert result.diagnostics["assigned_dense_markers"] == 63
    assert result.diagnostics["index_reference_verified"] is False


def test_missing_dot_is_left_unobserved_without_breaking_other_indices():
    markers, rows, columns, truth = fixture()
    missing = np.all(markers == truth[4], axis=-1)
    observed = markers[~missing]
    result = match_marker_grid(
        observed, np.ones(len(observed)), truth, GridSpec(3, 3), rows, columns, (9, 7)
    )

    assert result.confidence[4] == 0
    assert np.isnan(result.xy[4]).all()
    np.testing.assert_allclose(result.xy[np.arange(9) != 4], truth[np.arange(9) != 4])


def test_complete_extent_disagrees_with_a_periodic_one_row_shift():
    markers, rows, columns, truth = fixture()
    shifted = truth + [0, 12]
    result = match_marker_grid(
        markers, np.ones(len(markers)), shifted, GridSpec(3, 3), rows, columns, (9, 7)
    )

    assert not (result.confidence > 0).any()
    assert any(
        component["complete_extent"] for component in result.diagnostics["components"]
    )


def test_zero_markers_and_invalid_inputs_are_explicit():
    _, rows, columns, truth = fixture()
    result = match_marker_grid(
        np.empty((0, 2)), np.empty(0), truth, GridSpec(3, 3), rows, columns, (9, 7)
    )

    assert result.confidence.sum() == 0
    assert np.isnan(result.dense_xy).all()

    with pytest.raises(ValueError, match="Invalid"):
        match_marker_grid(
            np.array([[np.nan, 0]]),
            np.ones(1),
            truth,
            GridSpec(3, 3),
            rows,
            columns,
            (9, 7),
        )


def test_uv_centroid_estimator_preserves_subpixel_spots():
    height, width = 128, 128
    y, x = np.mgrid[:height, :width]
    truth = np.array([[30.3, 40.7], [54.2, 40.5], [30.4, 64.6], [54.1, 64.8]])
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:, :, 2] = 0.8
    image[:, :, 1] = 0.3

    for center_x, center_y in truth:
        image[:, :, 1] += 0.3 * np.exp(
            -((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * 1.1**2)
        )

    detected, _ = detect_uv_centroids(image, 24.0)

    assert len(detected) == len(truth)
    distances = np.linalg.norm(truth[:, None] - detected[None], axis=-1)
    assert np.max(distances.min(axis=-1)) < 0.2


def test_native_refinement_accepts_the_public_two_by_two_neighbor_shape(monkeypatch):
    from oneshotscan.markers.quality import refine_uv_prediction

    markers, rows, columns, truth = fixture()
    neighbors = np.tile(np.array([[24.0, 0.0], [0.0, 36.0]]), (9, 1, 1))
    monkeypatch.setattr(
        "oneshotscan.markers.quality.detect_uv_centroids",
        lambda image, pitch: (markers, np.ones(len(markers))),
    )
    prediction = {"xy": truth, "neighbors_px": neighbors}
    graph, detected, _ = refine_uv_prediction(
        np.zeros((128, 128, 3), dtype=np.float32),
        prediction,
        GridSpec(3, 3),
        rows,
        columns,
        prediction_hw=(128, 128),
        dense_shape=(9, 7),
    )

    np.testing.assert_allclose(graph.xy, truth)
    np.testing.assert_array_equal(detected, markers)


def test_duplicate_centroids_merge_without_combining_adjacent_physical_spots():
    from oneshotscan.markers.marker_graph import merge_close_centroids

    points = np.array([[10.0, 20.0], [10.3, 20.2], [11.0, 20.1], [22.0, 20.0]])
    strength = np.array([0.8, 1.0, 0.9, 0.6])
    merged, merged_strength = merge_close_centroids(points, strength, 3.0)

    assert len(merged) == 2
    np.testing.assert_allclose(
        merged[0], np.average(points[:3], axis=0, weights=strength[:3])
    )
    np.testing.assert_allclose(merged[1], points[3])
    np.testing.assert_allclose(merged_strength, [1.0, 0.6])


def test_verified_contour_and_grid_extent_resolve_periodic_anchor_translation():
    markers, rows, columns, truth = fixture()
    mask = np.zeros((132, 132), dtype=bool)
    mask[14:123, 24:109] = True
    result = match_marker_grid(
        markers,
        np.ones(len(markers)),
        truth + [0, 12],
        GridSpec(3, 3),
        rows,
        columns,
        (9, 7),
        paper_mask=mask,
        orientation_verified=True,
    )

    np.testing.assert_allclose(result.xy, truth)
    assert result.diagnostics["index_reference_verified"] is True
    assert result.diagnostics["components"][0]["boundary_reference_verified"]


def test_contour_proof_requires_orientation_and_observed_paper_boundaries():
    markers, rows, columns, truth = fixture()
    mask = np.zeros((132, 132), dtype=bool)
    mask[14:123, 24:109] = True

    for orientation, supplied_mask in [(False, mask), (True, np.ones_like(mask))]:
        result = match_marker_grid(
            markers,
            np.ones(len(markers)),
            truth + [0, 12],
            GridSpec(3, 3),
            rows,
            columns,
            (9, 7),
            paper_mask=supplied_mask,
            orientation_verified=orientation,
        )
        assert not (result.confidence > 0).any()
        assert result.diagnostics["index_reference_verified"] is False


def test_contour_reference_ignores_a_small_outside_grid_false_positive():
    markers, rows, columns, truth = fixture()
    markers = np.r_[markers, [[30.0, 8.0]]]
    mask = np.zeros((132, 132), dtype=bool)
    mask[14:123, 24:109] = True
    result = match_marker_grid(
        markers,
        np.ones(len(markers)),
        truth + [0, 12],
        GridSpec(3, 3),
        rows,
        columns,
        (9, 7),
        paper_mask=mask,
        orientation_verified=True,
    )

    np.testing.assert_allclose(result.xy, truth)
    assert result.diagnostics["index_reference_verified"] is True
    assert result.diagnostics["components"][0]["complete_extent"] is False


def test_observed_spacing_resolves_compressed_rows_without_doubling_a_missing_dot():
    from oneshotscan.markers.marker_graph import observed_material_directions

    positions = np.array([10, 22, 34, 40, 46, 52, 64, 76, 88], dtype=float)
    row, column = np.meshgrid(positions, np.arange(7) * 12 + 20, indexing="ij")
    markers = np.stack((column, row), axis=-1).reshape(-1, 2)
    learned = np.tile(np.array([[0.0, 12.0], [12.0, 0.0]]), (len(markers), 1, 1))
    middle = 4 * 7 + 3
    refined, updated = observed_material_directions(markers, learned)

    np.testing.assert_allclose(refined[middle, 0], [0, 6])
    assert updated[middle, 0]

    observed = np.delete(markers, middle + 7, axis=0)
    refined, _ = observed_material_directions(
        observed, np.delete(learned, middle + 7, 0)
    )

    np.testing.assert_allclose(refined[middle, 0], [0, 6])


def test_local_spacing_keeps_learned_direction_without_opposite_support():
    from oneshotscan.markers.marker_graph import observed_material_directions

    markers = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 0.0]])
    learned = np.tile(np.array([[0.0, 10.0], [10.0, 0.0]]), (3, 1, 1))
    refined, updated = observed_material_directions(markers, learned)

    np.testing.assert_array_equal(refined, learned)
    assert not updated.any()


def test_spacing_input_validation_and_empty_result():
    from oneshotscan.markers.marker_graph import observed_material_directions

    refined, updated = observed_material_directions(
        np.empty((0, 2)), np.empty((0, 2, 2))
    )

    assert refined.shape == (0, 2, 2)
    assert updated.shape == (0, 2)

    with pytest.raises(ValueError, match="finite"):
        observed_material_directions(np.array([[np.nan, 0]]), np.zeros((1, 2, 2)))


def test_contour_origin_enumeration_includes_windows_between_extreme_bounds():
    from oneshotscan.markers.marker_graph import _contour_origin_candidates

    relative = np.stack(
        np.meshgrid(np.arange(92), np.arange(61), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    origins, exhaustive = _contour_origin_candidates(relative, (89, 61))

    assert exhaustive
    assert origins == [(-3, 0), (-2, 0), (-1, 0), (0, 0)]


def test_contour_origin_enumeration_rejects_insufficient_window_coverage():
    from oneshotscan.markers.marker_graph import _contour_origin_candidates

    relative = np.stack(
        np.meshgrid(np.arange(100), np.arange(100), indexing="ij"), axis=-1
    ).reshape(-1, 2)
    origins, exhaustive = _contour_origin_candidates(relative, (89, 61))

    assert exhaustive
    assert origins == []


def test_uvdoc_contour_reference_does_not_certify_an_interior_ring():
    markers, rows, columns, truth = fixture()
    mask = np.zeros((150, 150), dtype=bool)
    mask[5:132, 15:118] = True
    result = match_marker_grid(
        markers,
        np.ones(len(markers)),
        truth,
        GridSpec(3, 3),
        rows,
        columns,
        (9, 7),
        paper_mask=mask,
        orientation_verified=True,
    )

    assert not result.dense_reference_verified.any()
    assert result.diagnostics["index_reference_verified"] is False
    assert result.diagnostics["components"][0]["boundary_origin_search_exhaustive"]


def test_per_marker_directions_use_explicit_field_and_preserve_reference_rejection():
    markers, rows, columns, truth = fixture()
    directions = np.tile([[0.0, 12.0], [12.0, 0.0]], (len(markers), 1, 1))
    result = match_marker_grid(
        markers,
        np.ones(len(markers)),
        truth,
        GridSpec(3, 3),
        rows,
        columns,
        (9, 7),
        neighbors_px=np.ones((9, 4)),
        marker_directions_px=directions,
    )

    np.testing.assert_allclose(result.xy, truth)
    assert result.diagnostics["direction_source"] == "dense_learned_field"
    assert not result.diagnostics["index_reference_verified"]

    shifted = match_marker_grid(
        markers,
        np.ones(len(markers)),
        truth + [0, 12],
        GridSpec(3, 3),
        rows,
        columns,
        (9, 7),
        marker_directions_px=directions,
    )

    assert not (shifted.confidence > 0).any()

    with pytest.raises(ValueError, match="Per-marker"):
        match_marker_grid(
            markers,
            np.ones(len(markers)),
            truth,
            GridSpec(3, 3),
            rows,
            columns,
            (9, 7),
            marker_directions_px=directions[:, 0],
        )
