"""Capture separation, cache integrity, calibration and real fitting controls."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from oneshotscan.data.affine_verifier_data import file_sha256
from oneshotscan.evaluation.affine_verifier_training import (
    capture_partitions,
    choose_threshold,
    classification_metrics,
    load_observation_data,
    predict_cached,
    train,
    untrained_cycle_rule,
)
from oneshotscan.geometry.affine_verifier import load_affine_verifier


def observation_report(root):
    root.mkdir()
    records = []

    for source in ("doc3d", "uvdoc-raw"):
        for index in range(3):
            identifier = f"{source}-{index}"
            path = root / f"{identifier}.npz"
            metadata = np.zeros((2, 20), dtype=np.float32)
            metadata[:, :4] = [1, 0, 0, 1]
            metadata[:, 12] = 0.99
            metadata[1, 14] = np.log(2)
            errors = np.array([0.2, 0.01], dtype=np.float32)
            patches = np.full((2, 8, 48, 48), 128, dtype=np.uint8)
            patches[1, :, 10:38, 10:38] = 220
            np.savez_compressed(
                path,
                patches=patches,
                metadata=metadata,
                relative_affine_error=errors,
                labels=(errors <= 0.05).astype(np.float32),
            )
            records.append(
                {
                    "id": identifier,
                    "source_dataset": source,
                    "split": "train",
                    "path": path.name,
                    "sha256": file_sha256(path),
                    "pairs": 2,
                }
            )

    report = {
        "schema": "oneshotscan-affine-verifier-data-v1",
        "complete": True,
        "manifest_sha256": "synthetic-test-manifest",
        "seed": 71,
        "maximum_motifs": 256,
        "maximum_pairs_per_capture": 24,
        "good_relative_affine_error": 0.05,
        "sources_sha256": {"fixture": "synthetic-test-only"},
        "records": records,
    }
    path = root / "report.json"
    path.write_text(json.dumps(report))
    return path


def test_cache_replays_all_supported_observations_and_recorded_hashes(tmp_path):
    path = observation_report(tmp_path / "data")
    data = load_observation_data([path])
    assert data["patches"].shape == (12, 8, 48, 48)
    assert data["selected_capture_count"] == 6
    assert len(set(data["ids"])) == 6
    assert data["labels"].sum() == 6


def test_capture_partitions_are_disjoint_complete_seeded_and_source_balanced(tmp_path):
    data = load_observation_data([observation_report(tmp_path / "data")])
    training, calibration = capture_partitions(data["ids"], data["sources"], seed=71)
    repeated = capture_partitions(data["ids"], data["sources"], seed=71)
    np.testing.assert_array_equal(training, repeated[0])
    np.testing.assert_array_equal(calibration, repeated[1])
    assert not set(data["ids"][training]) & set(data["ids"][calibration])
    assert set(training) | set(calibration) == set(range(12))
    assert set(data["sources"][training]) == {"doc3d", "uvdoc-raw"}
    assert set(data["sources"][calibration]) == {"doc3d", "uvdoc-raw"}


def test_validation_data_is_rejected_before_training(tmp_path):
    path = observation_report(tmp_path / "data")
    report = json.loads(path.read_text())
    report["records"][0]["split"] = "validation"
    path.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="training captures"):
        load_observation_data([path])


def test_duplicate_shards_are_rejected(tmp_path):
    path = observation_report(tmp_path / "data")

    with pytest.raises(ValueError, match="unique"):
        load_observation_data([path, path])


def test_changed_array_hash_is_rejected(tmp_path):
    path = observation_report(tmp_path / "data")
    report = json.loads(path.read_text())
    array = path.parent / report["records"][0]["path"]
    array.write_bytes(array.read_bytes() + b"changed")

    with pytest.raises(ValueError, match="changed"):
        load_observation_data([path])


def test_wrong_recorded_pair_count_is_rejected(tmp_path):
    path = observation_report(tmp_path / "data")
    report = json.loads(path.read_text())
    report["records"][0]["pairs"] = 3
    path.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="inconsistent"):
        load_observation_data([path])


def test_auc_accounts_for_ties_and_threshold_uses_only_supplied_calibration():
    labels = np.array([0, 1, 0, 1])
    assert classification_metrics(np.full(4, 0.5), labels)["roc_auc"] == 0.5
    measured = classification_metrics(np.array([0.1, 0.9, 0.2, 0.8]), labels)
    assert measured["roc_auc"] == 1
    assert measured["precision"] == measured["recall"] == 1
    chosen = choose_threshold(np.array([0.1, 0.9, 0.2, 0.8]), labels)
    assert chosen["f_half"] == 1
    assert 0.2 < chosen["threshold"] <= 0.8


def test_untrained_rule_requires_real_cycle_support_and_well_conditioned_affines():
    metadata = np.zeros((3, 20), dtype=np.float32)
    metadata[:, :4] = [1, 0, 0, 1]
    metadata[:, 12] = 0.99
    metadata[:, 14] = np.log(2)
    metadata[1, 15] = 0.8
    metadata[2, :4] = [100, 0, 0, 0.01]
    np.testing.assert_array_equal(untrained_cycle_rule(metadata), [1, 0, 0])


def test_real_cpu_training_saves_safe_replayable_calibrated_verifier(tmp_path):
    path = observation_report(tmp_path / "data")
    output = tmp_path / "fit"
    summary = train([path], output, steps=3, batch=4, seed=71, device="cpu")
    assert summary["complete"] is True
    assert summary["cached_captures"] == 6
    assert summary["best_checkpoint_sha256"] == file_sha256(output / "best.pt")
    checkpoint = torch.load(output / "training-last.pt", weights_only=True)
    assert checkpoint["step"] == 3
    model, metadata = load_affine_verifier(output / "best.pt")
    assert 0 < metadata["threshold"] < 1
    data = load_observation_data([path])
    _, indices = capture_partitions(data["ids"], data["sources"], seed=71)
    predicted = predict_cached(model, data, indices)
    assert np.isfinite(predicted).all()

    with pytest.raises(ValueError, match="complete"):
        train([path], output, steps=3, batch=4, seed=71, device="cpu", resume=True)


def test_matched_training_records_shared_initial_weights_and_distinct_inputs(tmp_path):
    path = observation_report(tmp_path / "data")
    rgb = train([path], tmp_path / "rgb-fit", steps=2, batch=4, seed=71, device="cpu")
    control = train(
        [path],
        tmp_path / "registration-fit",
        steps=2,
        batch=4,
        seed=71,
        device="cpu",
        registration_only=True,
    )
    assert rgb["identity"]["initial_parameter_sha256"] == (
        control["identity"]["initial_parameter_sha256"]
    )
    assert rgb["identity"]["training_ids"] == control["identity"]["training_ids"]
    assert rgb["identity"]["calibration_ids"] == control["identity"]["calibration_ids"]
    assert rgb["identity"]["model"]["use_rgb_context"] is True
    assert control["identity"]["model"]["use_rgb_context"] is False
    assert rgb["identity"]["variant"] != control["identity"]["variant"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_real_cuda_training_uses_the_same_capture_separated_contract(tmp_path):
    path = observation_report(tmp_path / "data")
    summary = train(
        [path], tmp_path / "cuda-fit", steps=2, batch=4, seed=71, device="cuda"
    )
    assert summary["complete"] is True
    assert summary["resources"]["peak_cuda_allocated_bytes"] > 0
    assert summary["resources"]["device"] != "cpu"
