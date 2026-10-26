import numpy as np
import pytest

from oneshotscan.geometry.camera import Camera, triangulate
from oneshotscan.geometry.grid import (
    GridSpec,
    Observation,
    resize_points,
    verify_anchors,
)


def make_camera(translation=(0.0, 0.0, 1.0)):
    intrinsics = np.array([[400, 0, 127.5], [0, 400, 127.5], [0, 0, 1]])
    return Camera(intrinsics, np.eye(3), np.array(translation), (256, 256))


def test_grid_topology_and_nominal_order():
    spec = GridSpec(3, 4)

    assert spec.count == 12
    np.testing.assert_array_equal(
        spec.uv()[[0, 3, 8, 11]], [[0, 0], [1, 0], [0, 1], [1, 1]]
    )
    assert spec.edges().shape == (17, 2)
    assert spec.triangles().shape == (12, 3)


def test_half_pixel_resize_round_trip():
    points = np.array([[0.0, 0.0], [99.0, 49.0], [12.25, 24.75]])
    resized = resize_points(points, (50, 100), (512, 512))

    np.testing.assert_allclose(resize_points(resized, (512, 512), (50, 100)), points)
    np.testing.assert_allclose(resized[0], [2.06, 4.62])


def test_anchors_require_noncollinear_independent_indices():
    spec = GridSpec(3, 3)
    xy = spec.uv() * [200, 300] + [20, 10]
    observation = Observation(spec, xy, np.ones(spec.count))
    indices = np.array([0, 2, 6])
    verified = verify_anchors(observation, indices, xy[indices])

    assert verified.index_verified
    assert not observation.index_verified

    with pytest.raises(ValueError, match="collinear"):
        verify_anchors(observation, np.array([0, 1, 2]), xy[:3])

    with pytest.raises(ValueError, match="disagree"):
        verify_anchors(observation, indices, xy[indices] + 10)


def test_observation_does_not_accept_nonfinite_measurements():
    spec = GridSpec(2, 2)
    xy = spec.uv()
    xy[0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        Observation(spec, xy, np.ones(4))

    observation = Observation(spec, xy, np.array([0, 1, 1, 1]))

    assert not observation.xy.flags.writeable


def test_camera_round_trip_ray_and_serialization():
    camera = make_camera()
    xyz = np.array([[0.05, 0.02, 0.2], [-0.1, 0.1, 0.0]])
    pixels, depth = camera.project(xyz)
    origin, directions = camera.rays(pixels)
    displacement = xyz - origin
    normalized = displacement / np.linalg.norm(displacement, axis=-1, keepdims=True)

    np.testing.assert_allclose(directions, normalized)
    np.testing.assert_allclose(depth, [1.2, 1.0])
    np.testing.assert_allclose(
        Camera.from_dict(camera.to_dict()).intrinsics, camera.intrinsics
    )


def test_calibrated_triangulation_recovers_metric_points():
    camera = make_camera()
    projector = make_camera((-0.1, 0.0, 1.0))
    xyz = np.array([[0.0, 0.0, 0.0], [0.06, 0.05, 0.1], [-0.08, -0.02, -0.1]])
    camera_xy, _ = camera.project(xyz)
    projector_xy, _ = projector.project(xyz)
    result = triangulate(camera, projector, camera_xy, projector_xy)

    assert result.valid.all()
    np.testing.assert_allclose(result.xyz, xyz, atol=1e-12)
    assert np.max(result.reprojection_px) < 1e-10


def test_parallel_rays_are_rejected_not_filled():
    camera = make_camera()
    pixels = np.array([[100.0, 100.0], [150.0, 170.0]])
    result = triangulate(camera, camera, pixels, pixels)

    assert not result.valid.any()
    assert np.isnan(result.xyz).all()


def test_invalid_rotation_is_rejected():
    camera = make_camera()

    with pytest.raises(ValueError, match="orthonormal"):
        Camera(camera.intrinsics, 2 * np.eye(3), camera.translation, (256, 256))


def test_grid_dimensions_and_anchor_indices_cannot_be_silently_truncated():
    with pytest.raises(ValueError, match="integers"):
        GridSpec(3.5, 3)

    spec = GridSpec(3, 3)
    xy = spec.uv() * 100
    observation = Observation(spec, xy, np.ones(spec.count))

    with pytest.raises(ValueError, match="integers"):
        verify_anchors(observation, np.array([0.5, 2, 6]), xy[[0, 2, 6]])
