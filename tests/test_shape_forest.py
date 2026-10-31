"""Interpolation, tree fitting, source conditioning and safe replay."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from oneshotscan.geometry.shape_forest import (
    ShapeForestConfig,
    ShapeIndexedForest,
    analysis_gray,
    bilinear_pixels,
    initial_geometry,
    sample_shape_features,
)


@pytest.mark.parametrize(
    "settings",
    [
        {"grid_hw": None},
        {"grid_hw": (2, 7)},
        {"stages": 0},
        {"feature_pool": True},
        {"depth": 0},
        {"minimum_leaf": 0},
        {"shrinkage": np.nan},
        {"shrinkage": 1.1},
        {"seed": -1},
    ],
)
def test_invalid_forest_configuration(settings):
    with pytest.raises(ValueError):
        ShapeForestConfig(**settings)


def test_pixel_sampler_identity_fractional_weights_and_zero_padding():
    values = np.arange(12, dtype=np.float32).reshape(1, 3, 4, 1)
    points = np.array([[[0, 0], [3, 2], [1.5, 0.5], [-4, 2], [-0.5, 0]]])
    sampled = bilinear_pixels(values, points)
    np.testing.assert_allclose(sampled[0, :, 0], [0, 11, 3.5, 0, 0], atol=1e-7)


def test_analysis_features_are_finite_and_validate_rgb():
    photo = np.full((80, 60, 3), 0.8, dtype=np.float32)
    gray = analysis_gray(photo, 64)
    assert gray.shape == (64, 64)
    assert np.isfinite(gray).all()
    np.testing.assert_allclose(gray, 1, atol=1e-5)

    with pytest.raises(ValueError):
        analysis_gray(np.full((80, 60, 3), np.nan), 64)

    with pytest.raises(ValueError):
        analysis_gray(photo * 2, 64)


def test_local_sites_follow_shape_and_global_sites_remain_in_the_photo_frame():
    y, x = np.meshgrid(np.linspace(0, 1, 32), np.linspace(0, 1, 32), indexing="ij")
    images = (y * y + 0.1 * x)[None].astype(np.float32)
    shape = initial_geometry((9, 7))[:-1].reshape(1, 9, 7, 2)
    perturbed = shape.copy()
    perturbed[..., 1] += 0.05 * np.sin(shape[..., 0] * 5)
    probes = np.array([[[0.2, 0.3], [0.8, 0.7]]] * 2, dtype=np.float32)
    flags = np.array([True, False])
    first = sample_shape_features(images, shape, probes, flags)
    second = sample_shape_features(images, perturbed, probes, flags)
    np.testing.assert_array_equal(first[:, 0], second[:, 0])
    assert np.max(np.abs(first[:, 1] - second[:, 1])) > 1e-3


def tiny_training_data():
    rng = np.random.default_rng(73)
    images = rng.uniform(0, 1, (8, 32, 32)).astype(np.float32)
    config = ShapeForestConfig(
        grid_hw=(9, 7),
        stages=64,
        feature_pool=32,
        depth=3,
        minimum_leaf=1,
        shrinkage=0.25,
        seed=79,
    )
    targets = np.broadcast_to(initial_geometry(config.grid_hw), (8, 127)).copy()
    targets += rng.normal(0, 0.04, targets.shape).astype(np.float32)
    return config, images, targets


def test_training_fits_eight_synthetic_shapes_and_matches_its_own_inference():
    config, images, targets = tiny_training_data()
    history = []
    model = ShapeIndexedForest(config).fit(
        images, targets, progress=lambda stage, value: history.append((stage, value))
    )
    prediction, trace = model.predict(images, trace=True)
    errors = np.linalg.norm(
        (prediction[:, :-1] - targets[:, :-1]).reshape(8, -1, 2), axis=-1
    )
    assert float(np.quantile(errors, 0.95)) < 1e-3
    np.testing.assert_array_equal(history[-1][1], prediction)
    np.testing.assert_array_equal(trace[-1], prediction)
    assert len(trace) == config.stages

    with pytest.raises(ValueError):
        model.fit(images, targets)


def test_seeded_training_and_nonpickle_serialization_replay_exactly(tmp_path):
    config, images, targets = tiny_training_data()
    first = ShapeIndexedForest(config).fit(images, targets)
    second = ShapeIndexedForest(config).fit(images, targets)
    np.testing.assert_array_equal(first.predict(images), second.predict(images))
    path = tmp_path / "forest.npz"
    first.provenance = {"training_sources": ["doc3d", "uvdoc-raw"]}
    first.save(path)
    restored = ShapeIndexedForest.load(path)
    assert restored.provenance == first.provenance
    np.testing.assert_array_equal(first.predict(images), restored.predict(images))

    with np.load(path, allow_pickle=False) as arrays:
        assert all(arrays[key].dtype.kind != "O" for key in arrays.files)


def test_loader_rejects_cyclic_tree_references(tmp_path):
    config, images, targets = tiny_training_data()
    model = ShapeIndexedForest(config).fit(images, targets)
    model.trees[0]["left"][0] = 0
    path = tmp_path / "cyclic.npz"
    model.save(path)

    with pytest.raises(ValueError, match="cyclic"):
        ShapeIndexedForest.load(path)


def test_inference_does_not_import_neural_or_training_runtimes(tmp_path):
    config, images, targets = tiny_training_data()
    model = ShapeIndexedForest(config).fit(images, targets)
    path = tmp_path / "forest.npz"
    model.save(path)
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'sklearn', 'onnxruntime'}:
        raise RuntimeError('A training or neural runtime was requested')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.geometry.shape_forest import ShapeIndexedForest
import sys
model = ShapeIndexedForest.load(sys.argv[1])
result = model.predict(np.ones((1, 32, 32), dtype=np.float32))
assert result.shape == (1, 127)
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
