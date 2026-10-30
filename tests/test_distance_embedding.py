import numpy as np
import pytest

from oneshotscan.geometry.distance_embedding import (
    align_rigid,
    reconstruct_distances,
    rectangle_chart,
    squared_distances,
)


def test_exact_pairwise_distances_reconstruct_a_plane_up_to_rigid_gauge():
    points = np.random.default_rng(1193).random((40, 2))
    embedding = reconstruct_distances(squared_distances(points), refinement_steps=10)
    actual = align_rigid(embedding.points, points)
    np.testing.assert_allclose(actual, points, atol=1e-12)
    assert embedding.negative_spectral_fraction < 1e-12
    assert embedding.discarded_positive_fraction < 1e-12
    assert embedding.final_stress < 1e-12


def test_non_euclidean_predictions_report_projection_loss():
    points = np.random.default_rng(1199).random((20, 2))
    distances = squared_distances(points)
    distances[0, 1] = distances[1, 0] = 4
    embedding = reconstruct_distances(distances, refinement_steps=40)
    assert embedding.negative_spectral_fraction > 0.01
    assert embedding.final_stress > 0.01
    assert embedding.final_stress <= embedding.initial_stress + 1e-10


def test_distance_scale_is_not_removed_by_rigid_alignment():
    points = np.random.default_rng(1201).random((12, 2))
    reconstructed = reconstruct_distances(squared_distances(points * 2))
    actual = align_rigid(reconstructed.points, points)
    assert np.sqrt(np.mean((actual - points) ** 2)) > 0.1


def test_rectangle_chart_uses_embedded_rgb_corner_roles_without_reference_positions():
    points = np.array([[0, 0], [0.7, 0], [0.7, 1], [0, 1], [0.35, 0.25]])
    rotation = np.array([[0.6, 0.8], [0.8, -0.6]])
    moved = points @ rotation + [13, -7]
    actual, ratio, residual = rectangle_chart(moved)
    np.testing.assert_allclose(actual, points / [0.7, 1], atol=1e-12)
    assert abs(ratio - 0.7) < 1e-12
    assert residual < 1e-12


def test_disconnected_distance_constraints_are_rejected():
    points = np.random.default_rng(1213).random((8, 2))
    weights = np.zeros((8, 8))
    weights[:4, :4] = 1
    weights[4:, 4:] = 1

    with pytest.raises(ValueError, match="connected"):
        reconstruct_distances(squared_distances(points), weights=weights)


@pytest.mark.parametrize("defect", ["negative", "asymmetric", "diagonal", "nan"])
def test_invalid_squared_distance_matrices_are_rejected(defect):
    distances = squared_distances(np.random.default_rng(1217).random((8, 2)))

    if defect == "negative":
        distances[0, 1] = distances[1, 0] = -1
    elif defect == "asymmetric":
        distances[0, 1] += 1
    elif defect == "diagonal":
        distances[0, 0] = 1
    else:
        distances[0, 1] = np.nan

    with pytest.raises(ValueError):
        reconstruct_distances(distances)
