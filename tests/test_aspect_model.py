from dataclasses import replace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.aspect_model import (
    AspectConfig,
    AspectNet,
    FEATURE_COUNT,
    SCHEMA,
    aspect_features,
    load_aspect_checkpoint,
)


def planar_samples():
    # A known rectangular plane under unequal focal lengths and oblique pose.
    fraction = np.arange(8) / 8
    points = np.concatenate(
        [
            np.c_[fraction, np.zeros(8)],
            np.c_[np.ones(8), fraction],
            np.c_[1 - fraction, np.ones(8)],
            np.c_[np.zeros(8), 1 - fraction],
        ]
    )
    angle_x, angle_y = 0.3, 0.5
    rotation_x = np.array(
        [
            [1, 0, 0],
            [0, np.cos(angle_x), -np.sin(angle_x)],
            [0, np.sin(angle_x), np.cos(angle_x)],
        ]
    )
    rotation_y = np.array(
        [
            [np.cos(angle_y), 0, np.sin(angle_y)],
            [0, 1, 0],
            [-np.sin(angle_y), 0, np.cos(angle_y)],
        ]
    )
    width, height = 0.8, 1.3
    world = np.c_[points * [width, height], np.zeros(32)]
    camera = world @ (rotation_y @ rotation_x).T + [0.1, -0.2, 4]
    intrinsics = np.array([[900, 0, 320], [0, 1100, 240], [0, 0, 1]], dtype=float)
    homogeneous = camera @ intrinsics.T
    return homogeneous[:, :2] / homogeneous[:, 2:], intrinsics, width / height, points


def test_projective_features_expose_unit_boundary_and_preserve_planar_ratio():
    samples, intrinsics, ratio, expected_unit = planar_samples()
    features = aspect_features(samples, intrinsics, profile="projective")
    legacy = aspect_features(samples, intrinsics)

    assert features.shape == (AspectConfig(profile="projective").feature_count,)
    np.testing.assert_array_equal(features[:FEATURE_COUNT], legacy)
    assert np.exp(features[FEATURE_COUNT - 1]) == pytest.approx(ratio, rel=1e-5)
    np.testing.assert_allclose(
        features[FEATURE_COUNT : FEATURE_COUNT + 64].reshape(32, 2),
        expected_unit,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        np.linalg.norm(features[-9:].reshape(3, 3), axis=0), 1, atol=1e-6
    )
    model = AspectNet(AspectConfig(profile="projective"))
    predicted = model(torch.from_numpy(features)[None])
    assert float(predicted.detach()[0]) == pytest.approx(np.log(ratio), abs=1e-6)


def test_features_are_invariant_to_calibrated_pixel_translation_and_resize():
    samples, intrinsics, _, _ = planar_samples()
    transform = np.array([[0.7, 0, 83], [0, 1.2, -41], [0, 0, 1]], dtype=float)
    mapped = cv2.perspectiveTransform(samples[None].astype(float), transform)[0]
    expected = aspect_features(samples, intrinsics, profile="projective")
    actual = aspect_features(mapped, transform @ intrinsics, profile="projective")
    np.testing.assert_allclose(actual, expected, atol=5e-6)


def test_aspect_configuration_preserves_old_checkpoints_and_new_profiles(tmp_path):
    for profile in ("boundary", "projective"):
        config = AspectConfig(profile=profile)
        model = AspectNet(config)
        payload = {
            "schema": SCHEMA,
            "config": config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {"role": "checkpoint contract; no training"},
        }
        if profile == "boundary":
            payload.pop("config")

        path = tmp_path / (profile + ".pt")
        torch.save(payload, path)
        recovered, _ = load_aspect_checkpoint(path)
        features = torch.randn(2, config.feature_count)
        torch.testing.assert_close(model(features), recovered(features), rtol=0, atol=0)
        assert recovered.config == config

    with pytest.raises(ValueError, match="profile"):
        replace(config, profile="unknown")

    with pytest.raises(ValueError, match="multiple of eight"):
        replace(config, width=True)


def test_training_profiles_share_identical_geometry_draws_and_labels():
    from oneshotscan.aspect_training import augment_mesh

    y, x = np.meshgrid(np.linspace(0, 1.4, 11), np.linspace(0, 1, 9), indexing="ij")
    mesh = np.stack((x, y, 0.1 * np.sin(x * 3)), axis=-1)
    original = mesh.copy()
    legacy, first = augment_mesh(mesh, np.random.default_rng(103))
    projective, second = augment_mesh(
        mesh, np.random.default_rng(103), profile="projective"
    )

    np.testing.assert_array_equal(projective[:FEATURE_COUNT], legacy)
    np.testing.assert_array_equal(mesh, original)
    assert first == second
    assert np.isfinite(projective).all()
