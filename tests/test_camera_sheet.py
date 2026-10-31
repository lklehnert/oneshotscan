import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from oneshotscan.geometry.camera_sheet import (
    canonical_sheet,
    fit_camera_annotations,
    image_coordinates,
    project_sheet,
)


def sample_sheet(*, planar=False):
    y, x = np.meshgrid(
        np.linspace(-0.7, 0.7, 13), np.linspace(-0.5, 0.5, 11), indexing="ij"
    )
    z = np.zeros_like(x) if planar else 0.12 * np.sin(4 * x) * np.cos(3 * y)
    return np.stack((x, y, z), axis=-1)


def sample_camera():
    return np.array(
        [
            [1.4, 0.15, 0.1, 0.05],
            [-0.05, 1.1, 0.15, -0.08],
            [0.12, 0.05, 0.25, 1.0],
        ]
    )


def test_canonical_frame_preserves_rigid_motion_and_material_scale():
    xyz = sample_sheet()
    rotation = Rotation.from_rotvec([0.3, -0.2, 0.7]).as_matrix()
    transformed = xyz @ rotation.T * 3.7 + np.array([4.0, -8.0, 12.0])
    original = canonical_sheet(xyz)
    recovered = canonical_sheet(transformed)
    np.testing.assert_allclose(original.points, recovered.points, atol=1e-14)
    np.testing.assert_allclose(original.axes.T @ original.axes, np.eye(3), atol=1e-14)
    assert np.linalg.det(original.axes) == pytest.approx(1.0)
    assert recovered.width == pytest.approx(original.width * 3.7)
    width = np.linalg.norm(np.diff(original.points, axis=1), axis=-1).sum(axis=1)
    assert width.mean() == pytest.approx(1.0)


@pytest.mark.parametrize("image_hw", [(1920, 1080), (1080, 1920), (640, 640)])
@pytest.mark.parametrize("planar", [False, True])
def test_annotation_camera_control_recovers_known_central_projection(image_hw, planar):
    xyz = sample_sheet(planar=planar)
    expected, valid, _ = project_sheet(xyz, sample_camera(), image_hw)
    assert valid.all()
    fitted = fit_camera_annotations(xyz, expected, image_hw)
    assert fitted["supported"].all()
    assert fitted["errors"].shape == xyz.shape[:2]
    np.testing.assert_allclose(fitted["predicted_xy"], expected, atol=2e-6)
    np.testing.assert_allclose(fitted["camera"][2, 3], 1.0)


def test_annotation_control_retains_noisy_points_in_its_error_distribution():
    xyz = sample_sheet()
    xy, _, _ = project_sheet(xyz, sample_camera(), (1920, 1080))
    xy[0, 0] += [4.0, -6.0]
    fitted = fit_camera_annotations(xyz, xy, (1920, 1080))
    assert fitted["errors"].size == xyz.shape[0] * xyz.shape[1]
    assert fitted["errors"][0, 0] > 5.0
    assert fitted["errors"].max() > np.median(fitted["errors"]) * 10


def test_projection_reports_negative_depth_without_filtering_the_grid():
    xyz = sample_sheet()
    camera = sample_camera()
    camera[2] = [0, 0, 0, -1]
    xy, supported, depth = project_sheet(xyz, camera, (1920, 1080))
    assert xy.shape == (*xyz.shape[:2], 2)
    assert not supported.any()
    assert (depth == -1).all()
    assert np.isfinite(xy).all()


def test_pixel_center_normalization_roundtrips_rectangular_source_frames():
    xy = np.array([[0.0, 0.0], [1079.0, 1919.0], [312.5, 791.25]])
    normalized = image_coordinates(xy, (1920, 1080))
    recovered = (normalized + 1) * np.array([1080, 1920]) / 2 - 0.5
    np.testing.assert_allclose(recovered, xy, atol=1e-12)


def test_degenerate_or_incomplete_annotations_are_refused():
    with pytest.raises(ValueError, match="degenerate"):
        canonical_sheet(np.zeros((7, 5, 3)))

    xyz = sample_sheet()
    xy, _, _ = project_sheet(xyz, sample_camera(), (1920, 1080))

    with pytest.raises(ValueError, match="must correspond"):
        fit_camera_annotations(xyz, xy[:-1], (1920, 1080))

    xyz[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="complete finite"):
        canonical_sheet(xyz)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_camera_control_rejects_invalid_optimization_budgets(budget):
    xyz = sample_sheet()
    xy, _, _ = project_sheet(xyz, sample_camera(), (1920, 1080))

    with pytest.raises(ValueError, match="positive"):
        fit_camera_annotations(xyz, xy, (1920, 1080), maximum_evaluations=budget)
