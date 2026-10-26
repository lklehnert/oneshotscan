import numpy as np
import pytest

from oneshotscan.markers.correspondence import (
    filter_graph_observations,
    grid_observation_support,
)
from oneshotscan.markers.marker_graph import MarkerGraphResult


def grid():
    row, column = np.meshgrid(np.arange(13), np.arange(11), indexing="ij")
    xy = np.stack((20 + 8 * column, 10 + 10 * row), axis=-1).astype(float)
    return xy, np.ones((13, 11)), np.ones((13, 11), dtype=bool)


def test_affine_grid_and_uniform_similarity_keep_all_observations():
    xy, confidence, verified = grid()
    original = xy.copy()
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])

    for coordinates in (xy, 7 * xy @ rotation + [100, -50]):
        supported, report = grid_observation_support(coordinates, confidence, verified)

        assert supported.all()
        assert report["rejected_nodes"] == 0
        assert report["coordinates_changed"] is False

    np.testing.assert_array_equal(xy, original)


def test_one_pitch_outlier_and_shifted_column_patch_lose_cross_axis_support():
    xy, confidence, verified = grid()
    xy[3, 3] += [8, 0]
    xy[5:10, 7] += [8, 0]
    supported, _ = grid_observation_support(xy, confidence, verified)

    assert not supported[3, 3]
    assert not supported[7, 7]
    assert supported[2, 2]
    assert supported[7, 3]


def test_sharp_piecewise_affine_crease_does_not_require_equal_derivatives():
    xy, confidence, verified = grid()
    row, column = np.meshgrid(np.arange(13), np.arange(11), indexing="ij")
    xy[..., 0] = np.where(column <= 5, 20 + 8 * column, 60 + 3 * (column - 5))
    xy[..., 1] = 10 + 10 * row + 4 * np.abs(column - 5)
    original = xy.copy()
    supported, _ = grid_observation_support(xy, confidence, verified)

    assert supported.all()
    np.testing.assert_array_equal(xy, original)


def test_missing_and_unverified_neighbors_never_become_observation_support():
    xy, confidence, verified = grid()
    xy[4, 4] = np.nan
    confidence[4, 4] = 0
    verified[:, 6:] = False
    supported, _ = grid_observation_support(xy, confidence, verified)

    assert not supported[4, 4]
    assert not supported[:, 6:].any()
    assert supported[7, 3]
    assert np.isnan(xy[4, 4]).all()
    assert not verified[:, 6:].any()


def test_graph_filter_preserves_coordinates_proof_and_unverified_diagnostics():
    xy, confidence, verified = grid()
    xy[3, 3] += [8, 0]
    verified[6, 6] = False
    rows, columns = np.array([1, 3, 7]), np.array([1, 3, 7])
    selection = np.ix_(rows, columns)
    graph = MarkerGraphResult(
        xy[selection].reshape(-1, 2),
        confidence[selection].reshape(-1),
        xy,
        confidence,
        verified,
        {},
    )
    filtered = filter_graph_observations(graph, rows, columns)

    np.testing.assert_array_equal(filtered.dense_xy, graph.dense_xy)
    np.testing.assert_array_equal(
        filtered.dense_reference_verified, graph.dense_reference_verified
    )
    assert filtered.dense_confidence[3, 3] == 0
    assert graph.dense_confidence[3, 3] == 1
    assert filtered.dense_confidence[6, 6] == 1
    assert not filtered.dense_reference_verified[6, 6]
    assert filtered.diagnostics["observation_support"]["reference_created"] is False


def test_invalid_weights_shape_and_fraction_are_rejected():
    xy, confidence, verified = grid()

    for invalid in (0, 0.5, np.nan):
        with pytest.raises(ValueError, match="Local grid support"):
            grid_observation_support(
                xy, confidence, verified, maximum_relative_error=invalid
            )

    with pytest.raises(ValueError, match="Local grid support"):
        grid_observation_support(xy, confidence[:, :-1], verified)
