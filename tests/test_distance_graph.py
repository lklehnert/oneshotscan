"""Numerical controls for the fresh intrinsic-distance decoder."""

import numpy as np
import pytest

from oneshotscan.geometry.distance_graph import (
    distance_graph_edges,
    lattice_triangles,
    realize_distance_graph,
)


def irregular_chart(grid_hw=(11, 9)):
    height, width = grid_hw
    u, v = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
    x = 0.7 * u + 0.04 * np.sin(np.pi * u) * np.sin(np.pi * v)
    y = 1.3 * v + 0.025 * np.sin(2 * np.pi * u) * np.sin(np.pi * v)
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def distances(points, faces):
    edges, _ = distance_graph_edges(len(points), faces)
    return np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=-1)


def rigid_alignment(points, target):
    centered = points - points.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    left, _, right = np.linalg.svd(centered.T @ target_centered)
    rotation = left @ right
    assert np.linalg.det(rotation) > 0
    return centered @ rotation + target.mean(axis=0)


@pytest.mark.parametrize("scale", [0.001, 1.0, 1000.0])
def test_exact_irregular_chart_recovered_up_to_rigid_gauge(scale):
    points = irregular_chart() * scale
    faces = lattice_triangles((11, 9))
    result = realize_distance_graph(len(points), faces, distances(points, faces))
    aligned = rigid_alignment(result.coordinates, points)

    np.testing.assert_allclose(aligned, points, atol=scale * 2e-9, rtol=0)
    assert result.diagnostics["relative_length_error"]["maximum"] < 1e-8
    assert result.diagnostics["local_orientation_valid"]
    assert not result.diagnostics["global_overlap_checked"]


def test_face_order_and_uniform_weight_scale_do_not_change_chart():
    points = irregular_chart()
    faces = lattice_triangles((11, 9))
    faces = np.random.default_rng(27).permutation(faces)
    lengths = distances(points, faces)
    result = realize_distance_graph(
        len(points), faces, lengths, weights=np.full(len(lengths), 3.0)
    )

    np.testing.assert_allclose(
        rigid_alignment(result.coordinates, points), points, atol=2e-9, rtol=0
    )


def test_single_triangle():
    points = np.array([[0.0, 0.0], [0.7, 0.2], [0.1, 1.1]])
    faces = np.array([[0, 1, 2]])
    result = realize_distance_graph(3, faces, distances(points, faces))

    np.testing.assert_allclose(
        rigid_alignment(result.coordinates, points), points, atol=1e-12, rtol=0
    )
    assert result.diagnostics["angular_residual_radians"]["maximum"] == 0


def test_small_distance_noise_control():
    points = irregular_chart((17, 13))
    faces = lattice_triangles((17, 13))
    lengths = distances(points, faces)
    noisy = lengths * np.exp(np.random.default_rng(31).normal(0, 1e-4, len(lengths)))
    result = realize_distance_graph(len(points), faces, noisy)
    aligned = rigid_alignment(result.coordinates, points)
    errors = np.linalg.norm(aligned - points, axis=-1)

    assert np.quantile(errors, 0.95) < 0.001
    assert result.diagnostics["angular_residual_radians"]["maximum"] > 0
    assert result.diagnostics["relative_length_error"]["maximum"] > 0


@pytest.mark.parametrize("shape", [(1, 3), (2, 1), (2.0, 4), (True, 4), (3,)])
def test_invalid_lattice(shape):
    with pytest.raises(ValueError, match="lattice"):
        lattice_triangles(shape)


@pytest.mark.parametrize(
    "count,faces",
    [
        (4, [[0, 1, 2]]),
        (3, [[0, 1, 1]]),
        (3, [[0, 1, 2], [2, 1, 0]]),
        (3, [[0.0, 1.0, 2.0]]),
        (3, [[0, 1, 3]]),
        (3, [[-1, 1, 2]]),
        (5, [[0, 1, 2], [1, 0, 3], [0, 1, 4]]),
        (4, [[0, 1, 2], [0, 3, 2]]),
    ],
)
def test_invalid_faces(count, faces):
    with pytest.raises(ValueError):
        distance_graph_edges(count, np.asarray(faces))


def test_disconnected_dual_graph_is_rejected():
    faces = np.array([[0, 1, 2], [3, 4, 5]])

    with pytest.raises(ValueError, match="connected shared-edge"):
        realize_distance_graph(6, faces, np.ones(6))


def test_vertex_connected_but_not_edge_connected_is_rejected():
    faces = np.array([[0, 1, 2], [2, 3, 4]])

    with pytest.raises(ValueError, match="connected shared-edge"):
        realize_distance_graph(5, faces, np.ones(6))


@pytest.mark.parametrize(
    "lengths,weights",
    [
        ([1, 1, 3], None),
        ([1, 1, 2], None),
        ([0, 1, 1], None),
        ([-1, 1, 1], None),
        ([np.nan, 1, 1], None),
        ([np.inf, 1, 1], None),
        ([1, 1], None),
        ([1, 1, 1], [0, 1, 1]),
        ([1, 1, 1], [1, np.nan, 1]),
        ([1, 1, 1], [1, 1]),
    ],
)
def test_invalid_metrics(lengths, weights):
    with pytest.raises(ValueError):
        realize_distance_graph(3, np.array([[0, 1, 2]]), lengths, weights=weights)
