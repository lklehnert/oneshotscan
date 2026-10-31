from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from oneshotscan.evaluation.kernel_training import (
    fit_arrays,
    geometry_target,
    source_hashes,
    train_cache,
    training_holdout,
)
from oneshotscan.geometry.kernel_operator import (
    KernelConfig,
    RGBKernelOperator,
    file_hash,
)


def training_arrays(count=8):
    config = KernelConfig(coarse_edge=4, detail_edge=4, grid_hw=(3, 3))
    generator = np.random.default_rng(71)
    features = generator.normal(size=(count, 96)).astype(np.float32)
    targets = generator.uniform(0.15, 0.85, (count, 19)).astype(np.float32)
    ids = np.asarray([f"training-{index}" for index in range(count)])
    return config, features, targets, ids


def test_internal_holdout_keeps_every_rotation_of_a_capture_together():
    ids = np.repeat([f"capture-{index}" for index in range(50)], 4)
    train, validation = training_holdout(ids, 719)

    assert not (train & validation).any()
    assert (train | validation).all()
    assert not set(ids[train]) & set(ids[validation])
    assert len(set(ids[validation])) == 10
    np.testing.assert_array_equal(training_holdout(ids, 719)[0], train)


def test_geometry_targets_have_canonical_aspect_and_half_pixel_source_units():
    y, x = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 2, 7), indexing="ij")
    xyz = np.stack((x, y, x * 0), axis=-1)
    xy = xyz[..., :2] * np.array([20, 30]) + np.array([10, 15])
    target = geometry_target(xy, xyz, (64, 64), (9, 11))
    grid = target[:-1].reshape(9, 11, 2)
    np.testing.assert_allclose(grid[0, 0], np.array([10.5, 15.5]) / 64)
    np.testing.assert_allclose(grid[-1, -1], np.array([50.5, 45.5]) / 64)
    np.testing.assert_allclose(np.exp(target[-1]), 2)


def test_actual_fit_learns_training_outputs_and_replays_in_numpy():
    config, features, targets, ids = training_arrays()
    model, report = fit_arrays(features, targets, ids, config, device="cpu")
    grid, aspect = model.predict_features(features)
    prediction = np.concatenate((grid.reshape(8, -1), aspect[:, None]), axis=1)
    np.testing.assert_allclose(prediction, targets, atol=0.003)
    assert report["final_unique_training_ids"] == 8
    assert report["holdout_rows_for_selection"] == 0
    assert report["selection"] == []


def test_real_cache_model_pipeline_checks_hashes_before_loading_arrays(tmp_path):
    config, features, targets, ids = training_arrays()
    cache = tmp_path / "cache"
    cache.mkdir()
    data = cache / "training.npz"
    np.savez_compressed(data, features=features, targets=targets, ids=ids)
    metadata = {
        "schema": "oneshotscan-rgb-kernel-cache-v1",
        "configuration": asdict(config),
        "arrays_sha256": file_hash(data),
        "source_sha256": source_hashes(),
    }
    (cache / "provenance.json").write_text(json.dumps(metadata))
    output = tmp_path / "fit"
    report = train_cache(cache, output, device="cpu")
    restored = RGBKernelOperator.load(output / "model.npz")
    assert report["uses_development_capture_labels_for_selection"] is False
    assert report["model_sha256"] == file_hash(output / "model.npz")
    assert restored.predict_features(features)[0].shape == (8, 3, 3, 2)

    with pytest.raises(ValueError, match="existing"):
        train_cache(cache, output, device="cpu")

    with data.open("ab") as stream:
        stream.write(b"tampered")

    with pytest.raises(ValueError, match="changed"):
        train_cache(cache, tmp_path / "invalid", device="cpu")

    assert not (tmp_path / "invalid").exists()


def test_indistinguishable_training_features_are_reported():
    config, features, targets, ids = training_arrays()
    features[:] = 1

    with pytest.raises(ValueError, match="indistinguishable"):
        fit_arrays(features, targets, ids, config, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_gpu_fit_and_pure_numpy_inference_agree_on_training_values():
    config, features, targets, ids = training_arrays()
    model, report = fit_arrays(features, targets, ids, config, device="cuda")
    grid, aspect = model.predict_features(features)
    prediction = np.concatenate((grid.reshape(8, -1), aspect[:, None]), axis=1)
    np.testing.assert_allclose(prediction, targets, atol=0.003)
    assert report["resources"]["peak_cuda_allocated_bytes"] > 0
