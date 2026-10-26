import numpy as np
import pytest

from oneshotscan.geometry.interpolation import (
    Creases,
    dense_backward_map,
    fit_grid_values,
    fit_observation,
    four_corner_map,
    mesh_backward_map,
)
from oneshotscan.geometry.grid import GridSpec, Observation
from oneshotscan.geometry.surface import flatten_isometric_grid, refine_material_surface
from oneshotscan.markers.synthetic import strip_mesh


def test_confidence_weighted_affine_completion_keeps_missing_status():
    spec = GridSpec(5, 5)
    expected = spec.uv() @ np.array([[120.0, 15.0], [-10.0, 180.0]]) + [30, 40]
    values = expected.copy()
    confidence = np.ones(spec.count)
    confidence[[6, 12, 18]] = 0.0
    values[confidence == 0] = np.nan
    fitted = fit_grid_values(spec, values, confidence)

    np.testing.assert_allclose(fitted.values, expected, atol=1e-8)
    assert fitted.imputed.sum() == 3
    assert np.all(fitted.effective_confidence[fitted.imputed] == 0.0)


def test_unverified_periodic_indices_cannot_reach_geometry():
    spec = GridSpec(3, 3)
    observation = Observation(spec, spec.uv() * 100, np.ones(spec.count))

    with pytest.raises(ValueError, match="reference anchors"):
        fit_observation(observation)


def test_missing_nodes_without_prior_fail():
    spec = GridSpec(3, 3)
    confidence = np.ones(spec.count)
    confidence[4] = 0.0

    with pytest.raises(ValueError, match="nonzero"):
        fit_grid_values(spec, spec.uv(), confidence, smoothing=0.0)


def test_collinear_observations_fail():
    spec = GridSpec(3, 3)
    confidence = np.zeros(spec.count)
    confidence[:3] = 1.0

    with pytest.raises(ValueError, match="noncollinear"):
        fit_grid_values(spec, spec.uv(), confidence)


def test_explicit_crease_preserves_a_piecewise_affine_kink():
    spec = GridSpec(5, 5)
    xy = spec.uv() * [200, 300]
    xy[:, 0] -= 60.0 * np.maximum(spec.uv()[:, 0] - 0.5, 0.0)
    horizontal = np.zeros((spec.rows, spec.cols - 1), dtype=bool)
    horizontal[:, 1:3] = True
    creases = Creases(horizontal, np.zeros((spec.rows - 1, spec.cols), dtype=bool))
    smooth = fit_grid_values(spec, xy, np.ones(spec.count), smoothing=10.0)
    preserved = fit_grid_values(
        spec, xy, np.ones(spec.count), smoothing=10.0, creases=creases
    )

    assert np.max(np.abs(smooth.values - xy)) > 1.0
    np.testing.assert_allclose(preserved.values, xy, atol=1e-8)


@pytest.mark.parametrize("method", ["bilinear", "tps", "cell-homography"])
def test_affine_maps_are_exact(method):
    spec = GridSpec(3, 4)
    xy = spec.uv() * [63, 47]
    backward = dense_backward_map(spec, xy, (48, 64), method=method)
    x, y = np.meshgrid(np.arange(64), np.arange(48))

    assert backward.valid.all()
    np.testing.assert_allclose(backward.xy, np.stack((x, y), axis=-1), atol=1e-5)


def test_bow_tie_cell_is_invalid():
    spec = GridSpec(2, 2)
    points = np.array([[0, 0], [50, 50], [0, 50], [50, 0]], dtype=float)
    backward = dense_backward_map(spec, points, (32, 32))

    assert not backward.valid.any()
    assert backward.diagnostics["invalid_cells"] == 1


def test_independent_homography_shared_edge_mismatch_is_rejected():
    spec = GridSpec(3, 3)
    points = spec.uv() * 100
    points[4] += [15, 10]

    with pytest.raises(ValueError, match="shared-edge"):
        dense_backward_map(spec, points, (64, 64), method="cell-homography")


def test_four_corner_baseline_has_documented_corner_order():
    corners = np.array([[10, 20], [110, 20], [110, 220], [10, 220]], dtype=float)
    backward = four_corner_map(corners, (21, 11))

    np.testing.assert_allclose(backward.xy[[0, -1], [0, -1]], [[10, 20], [110, 220]])


def test_piecewise_affine_mesh_is_continuous_on_shared_edges():
    spec = GridSpec(4, 3)
    flat = spec.uv() * [2, 3]
    image = spec.uv() * [63, 47]
    backward = mesh_backward_map(flat, image, spec.triangles(), (48, 64))

    assert backward.valid.all()
    assert backward.diagnostics["ambiguous_pixels"] == 0
    np.testing.assert_allclose(backward.xy[24, 32], [32, 24], atol=1e-5)


def test_developable_strip_flattens_without_metric_strain():
    spec = GridSpec(5, 7)
    mesh, _ = strip_mesh(12, spec)
    flattened = flatten_isometric_grid(spec, mesh.xyz)

    assert flattened.converged
    assert flattened.relative_edge_rmse < 1e-8
    np.testing.assert_allclose(np.ptp(flattened.xy, axis=0), [0.21, 0.297], atol=1e-8)


def test_metric_surface_refinement_reduces_noise_in_flat_grid():
    spec = GridSpec(3, 3)
    expected = np.c_[spec.uv() * [0.21, 0.297], np.zeros(spec.count)]
    measured = expected + np.random.default_rng(4).normal(0.0, 0.0005, expected.shape)
    result = refine_material_surface(
        spec,
        measured,
        np.ones(spec.count),
        (0.21, 0.297),
        measurement_sigma=0.001,
        metric_sigma=0.0002,
        bending_weight=0.1,
    )

    assert result.metric_edge_rmse < 0.0003
    assert np.isfinite(result.xyz).all()


def test_metric_flattening_refuses_missing_depth_instead_of_hallucinating():
    spec = GridSpec(3, 3)
    xyz = np.c_[spec.uv(), np.zeros(spec.count)]
    xyz[4] = np.nan

    with pytest.raises(ValueError, match="complete finite"):
        flatten_isometric_grid(spec, xyz)


def test_global_cell_overlap_is_rejected_even_with_consistent_local_orientation():
    spec = GridSpec(3, 17)
    uv = spec.uv()
    angle = uv[:, 0] * 4 * np.pi
    radius = 20.0 + 20.0 * uv[:, 1]
    xy = np.c_[50.0 + radius * np.cos(angle), 50.0 + radius * np.sin(angle)]
    backward = dense_backward_map(spec, xy, (64, 64))

    assert backward.diagnostics["overlapping_cell_pairs"] > 0
    assert not backward.valid.any()


def test_four_corner_baseline_rejects_crossed_reference_polygon():
    corners = np.array([[0, 0], [40, 40], [40, 0], [0, 40]], dtype=float)

    with pytest.raises(ValueError, match="crossed"):
        four_corner_map(corners, (32, 32))


def test_scalar_grid_field_keeps_its_coordinate_dimension():
    spec = GridSpec(3, 3)
    field = (spec.uv()[:, :1] * 10.0) + 2.0
    fitted = fit_grid_values(spec, field, np.ones(spec.count))

    assert fitted.values.shape == (spec.count, 1)
    np.testing.assert_allclose(fitted.values, field, atol=1e-10)
