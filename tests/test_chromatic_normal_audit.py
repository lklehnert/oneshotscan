"""Annotation-assisted calibration tests do not supply inference inputs."""

import numpy as np
import pytest

from oneshotscan.evaluation.chromatic_normal_audit import (
    angular_errors,
    annotation_normals_at_locations,
    calibrated_holdout,
    unit_vectors,
)


def synthetic_normals():
    rng = np.random.default_rng(491)
    normals = rng.normal(size=(200, 3))
    normals[:, 2] = np.abs(normals[:, 2]) + 0.8
    return unit_vectors(normals)


def test_affine_directional_colors_support_heldout_normal_calibration():
    normals = synthetic_normals()
    colors = 0.5 + normals @ np.diag([0.2, 0.25, 0.3])
    train_mask = np.arange(len(normals)) % 2 == 0
    measured = calibrated_holdout(colors, normals, train_mask)
    assert measured["training_patches"] == measured["heldout_patches"] == 100
    assert measured["normal_to_rgb_design_rank"] == 4
    assert measured["rgb_to_normal_design_rank"] == 4
    assert measured["heldout_rgb_rms_per_channel"] < 1e-12
    assert measured["normal_errors_degrees"].max() < 1e-5
    assert np.median(measured["constant_normal_errors_degrees"]) > 10


def test_constant_color_has_no_advantage_over_constant_normal_baseline():
    normals = synthetic_normals()
    colors = np.full_like(normals, 0.5)
    train_mask = np.arange(len(normals)) % 2 == 0
    measured = calibrated_holdout(colors, normals, train_mask)
    assert measured["rgb_to_normal_design_rank"] == 1
    assert measured["heldout_rgb_r2_against_training_mean"] is None
    np.testing.assert_allclose(
        measured["normal_errors_degrees"],
        measured["constant_normal_errors_degrees"],
        atol=1e-10,
    )


def test_spatial_holdout_requires_both_calibration_and_test_samples():
    normals = synthetic_normals()

    with pytest.raises(ValueError, match="Each spatial half"):
        calibrated_holdout(normals, normals, np.ones(len(normals), dtype=bool))

    train = np.arange(len(normals)) < 7

    with pytest.raises(ValueError, match="Each spatial half"):
        calibrated_holdout(normals, normals, train)


def test_normal_raster_samples_known_tilted_plane_and_marks_outside_points():
    y, x = np.meshgrid(np.linspace(10, 30, 3), np.linspace(10, 40, 4), indexing="ij")
    xy = np.stack((x, y), axis=-1)
    xyz = np.stack((x / 30, y / 30, 0.3 * x / 30 + 0.2 * y / 30), axis=-1)
    locations = np.array([[15, 15], [25, 25], [0, 0]])
    normal, support = annotation_normals_at_locations(xy, xyz, locations, (41, 51))
    expected = unit_vectors(np.array([[-0.3, -0.2, 1.0]]))[0]
    np.testing.assert_array_equal(support, [True, True, False])
    np.testing.assert_allclose(
        normal[:2], np.broadcast_to(expected, (2, 3)), atol=1e-10
    )


def test_normal_angles_preserve_polarity_and_known_quarter_turn():
    expected = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
    actual = np.array([[0, 0, 2], [1, 0, 0], [0, 0, -1]])
    np.testing.assert_allclose(angular_errors(actual, expected), [0, 90, 180])


@pytest.mark.parametrize("bad", [np.zeros((2, 3)), np.full((2, 3), np.nan)])
def test_degenerate_normals_are_not_reported_as_zero_error(bad):
    with pytest.raises(ValueError, match="finite and nonzero"):
        unit_vectors(bad)
