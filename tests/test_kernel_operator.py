import json

import numpy as np
import pytest

from oneshotscan.geometry.kernel_operator import (
    KernelConfig,
    RGBKernelOperator,
    rgb_kernel_features,
    squared_distances,
)
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.kernel_scanner import RGBKernelScanner


def small_config():
    return KernelConfig(coarse_edge=4, detail_edge=4, grid_hw=(5, 7))


def flat_model():
    config = small_config()
    y, x = np.meshgrid(
        np.linspace(0.1, 0.9, 5), np.linspace(0.1, 0.9, 7), indexing="ij"
    )
    target = np.concatenate((np.stack((x, y), axis=-1).ravel(), [np.log(4 / 3)]))
    dimensions = config.coarse_edge**2 * 5 + config.detail_edge**2
    return RGBKernelOperator(
        config,
        np.zeros(dimensions),
        np.ones(dimensions),
        np.zeros((2, dimensions)),
        np.zeros((2, len(target))),
        target,
        0.5,
    )


def test_fixed_features_are_finite_and_preserve_byte_float_image_equivalence():
    image = np.random.default_rng(31).integers(0, 256, (90, 120, 3), dtype=np.uint8)
    config = small_config()
    first = rgb_kernel_features(image, config)
    second = rgb_kernel_features(image.astype(np.float32) / 255, config)

    assert len(first) == 96
    assert np.isfinite(first).all()
    np.testing.assert_allclose(first, second, atol=1e-7)

    with pytest.raises(ValueError, match="color"):
        rgb_kernel_features(np.zeros((90, 120), np.float32), config)


def test_distance_matrix_matches_explicit_mean_squared_feature_differences():
    rng = np.random.default_rng(47)
    first = rng.normal(size=(7, 13)).astype(np.float32)
    second = rng.normal(size=(11, 13)).astype(np.float32)
    expected = ((first[:, None] - second[None]) ** 2).mean(axis=-1)
    np.testing.assert_allclose(squared_distances(first, second), expected, atol=5e-7)

    with pytest.raises(ValueError, match="matching"):
        squared_distances(first, second[:, :3])


def test_model_save_load_replays_and_detects_numerical_artifact_changes(tmp_path):
    model = flat_model()
    path = tmp_path / "model.npz"
    model.save(path, provenance={"scope": "synthetic test"})
    restored = RGBKernelOperator.load(path)
    image = np.ones((90, 120, 3), np.float32) * 0.9
    first = model.predict(image)
    second = restored.predict(image)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1] == second[1]

    with pytest.raises(ValueError, match="existing"):
        model.save(path, provenance={})

    with path.open("ab") as stream:
        stream.write(b"changed")

    with pytest.raises(ValueError, match="changed"):
        RGBKernelOperator.load(path)


def test_nonfinite_and_inconsistent_model_arrays_are_rejected():
    config = small_config()

    with pytest.raises(ValueError, match="schema"):
        RGBKernelOperator(
            config,
            np.zeros(96),
            np.ones(96),
            np.zeros((1, 96)),
            np.zeros((1, 2)),
            np.zeros(2),
            1,
        )


def test_complete_kernel_scanner_preserves_native_source_units_and_exact_replay(
    tmp_path,
):
    model = flat_model()
    path = tmp_path / "model.npz"
    model.save(path, provenance={"scope": "synthetic test"})
    scanner = RGBKernelScanner(path, maximum_output_edge=256)
    photo = np.random.default_rng(59).uniform(0, 1, (180, 240, 3)).astype(np.float32)
    result = scanner.scan(photo)
    grid = result["grid"]["xy"]
    np.testing.assert_allclose(grid[0, 0], [23.5, 17.5], atol=1e-5)
    np.testing.assert_allclose(grid[-1, -1], [215.5, 161.5], atol=1e-5)
    np.testing.assert_allclose(result["aspect"]["width_over_height"], 4 / 3, atol=1e-6)
    replay = resample_bilinear_tiled(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert scanner.receipt["uses_learned_weights"] is True
    assert scanner.receipt["uses_neural_features"] is False
    assert result["diagnostics"]["geometry_annotations_at_inference"] is False
