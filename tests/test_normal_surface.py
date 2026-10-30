"""Physical invariants for the fresh normal-first reconstruction path."""

import numpy as np
import pytest

from oneshotscan.geometry.normal_surface import (
    camera_rays,
    fit_label_camera,
    grid_edges,
    integrate_normals,
    surface_normals,
)


def fixture_surface(height=25, width=19):
    u, v = np.meshgrid(np.linspace(-0.8, 0.8, width), np.linspace(-1, 1, height))
    z = 3 + 0.15 * np.sin(2 * u) + 0.1 * v**2
    xyz = np.stack((u, v, z), axis=-1)
    intrinsics = np.array([[520, 3, 319.5], [0, 510, 239.5], [0, 0, 1]])
    projected = xyz @ intrinsics.T
    xy = projected[..., :2] / projected[..., 2:]
    return xyz, xy, intrinsics


def test_dlt_recovers_nonplanar_camera():
    xyz, xy, intrinsics = fixture_surface()
    result = fit_label_camera(xyz.reshape(-1, 3), xy.reshape(-1, 2))
    assert result.positive_depth_fraction == 1
    assert result.reprojection_errors.max() < 1e-9
    np.testing.assert_allclose(result.intrinsics, intrinsics, atol=1e-8)
    np.testing.assert_allclose(result.rotation, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(result.translation, 0, atol=1e-9)


def test_dlt_is_invariant_to_world_rigid_frame():
    xyz, xy, intrinsics = fixture_surface()
    angle = 0.4
    rotation = np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    translated = xyz @ rotation.T + [4, -3, 2]
    result = fit_label_camera(translated.reshape(-1, 3), xy.reshape(-1, 2))
    assert result.reprojection_errors.max() < 1e-8
    np.testing.assert_allclose(result.intrinsics, intrinsics, atol=1e-7)


def test_dlt_uses_all_points_for_reported_errors():
    xyz, xy, _ = fixture_surface()
    xy = xy.copy().reshape(-1, 2)
    xy[1] += 1
    result = fit_label_camera(xyz.reshape(-1, 3), xy, max_fit_points=24)
    assert result.reprojection_errors.shape == (len(xy),)
    assert result.reprojection_errors[1] > 1


def test_planar_camera_labels_are_unidentifiable():
    xyz, xy, _ = fixture_surface()
    xyz[..., 2] = 3

    with pytest.raises(ValueError, match="Planar"):
        fit_label_camera(xyz.reshape(-1, 3), xy.reshape(-1, 2))


def test_ray_plane_integration_is_exact():
    _, xy, intrinsics = fixture_surface()
    rays = camera_rays(xy.reshape(-1, 2), intrinsics)
    normal = np.array([0.18, -0.25, -1.0])
    normals = np.broadcast_to(normal, rays.shape)
    depth = -3 / (rays @ normal)
    expected = rays * (depth / np.exp(np.log(depth).mean()))[:, None]
    recovered, diagnostics = integrate_normals(
        xy.reshape(-1, 2), normals, grid_edges(xy.shape[:2]), intrinsics
    )
    np.testing.assert_allclose(recovered, expected, atol=1e-11)
    assert diagnostics["unsupported_edge_fraction"] == 0
    assert diagnostics["log_depth_edge_rms"] < 1e-12


def test_curved_surface_integration_has_second_order_convergence():
    maximum_errors = []

    for height, width in ((61, 49), (121, 97)):
        xyz, xy, intrinsics = fixture_surface(height, width)
        normals = surface_normals(xyz)
        recovered, _ = integrate_normals(
            xy.reshape(-1, 2),
            normals.reshape(-1, 3),
            grid_edges(xy.shape[:2]),
            intrinsics,
        )
        expected = xyz.reshape(-1, 3) / np.exp(np.log(xyz[..., 2]).mean())
        maximum_errors.append(np.max(np.linalg.norm(recovered - expected, axis=-1)))

    assert maximum_errors[0] / maximum_errors[1] > 3.8
    assert maximum_errors[1] < 2e-5


def test_sign_of_normal_does_not_change_depth():
    xyz, xy, intrinsics = fixture_surface()
    normals = surface_normals(xyz).reshape(-1, 3)
    edges = grid_edges(xy.shape[:2])
    first, _ = integrate_normals(xy.reshape(-1, 2), normals, edges, intrinsics)
    second, _ = integrate_normals(xy.reshape(-1, 2), -normals, edges, intrinsics)
    np.testing.assert_array_equal(first, second)


def test_disconnected_graph_is_rejected():
    xyz, xy, intrinsics = fixture_surface()
    normals = surface_normals(xyz).reshape(-1, 3)
    edges = grid_edges(xy.shape[:2])
    edges = edges[(edges != 0).all(axis=1)]

    with pytest.raises(ValueError, match="connect"):
        integrate_normals(xy.reshape(-1, 2), normals, edges, intrinsics)


@pytest.mark.parametrize("fault", ["nan", "zero", "bad_edges", "singular_camera"])
def test_invalid_physical_inputs_are_rejected(fault):
    xyz, xy, intrinsics = fixture_surface()
    normals = surface_normals(xyz).reshape(-1, 3)
    xy = xy.reshape(-1, 2)
    edges = grid_edges(xyz.shape[:2])

    if fault == "nan":
        normals[0, 0] = np.nan
    elif fault == "zero":
        normals[0] = 0
    elif fault == "bad_edges":
        edges[0, 0] = len(xy)
    else:
        intrinsics[:] = 0

    with pytest.raises(ValueError):
        integrate_normals(xy, normals, edges, intrinsics)
