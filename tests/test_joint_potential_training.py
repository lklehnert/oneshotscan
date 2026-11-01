"""Strict full-corpus trainer identities and deterministic interrupted recovery."""

import json

import numpy as np
import pytest
import torch

from oneshotscan.data.joint_potential_data import prepare
from oneshotscan.evaluation.joint_potential_control import parameter_hash
from oneshotscan.evaluation.joint_potential_training import (
    balanced_rows,
    load_model,
    train,
)


def tiny_cache(tmp_path, monkeypatch):
    from test_joint_potential_data import FakePages, fake_manifest
    import oneshotscan.data.joint_potential_data as implementation

    manifest = tmp_path / "manifest.json"
    fake_manifest(manifest)
    monkeypatch.setattr(implementation, "RGBPages", FakePages)
    cache = tmp_path / "cache"
    prepare(manifest, cache, image_edge=32, views=2)
    return cache


def test_source_balancing_is_seeded_and_rejects_missing_sources():
    records = [{"source_dataset": source} for source in ("doc3d", "doc3d", "uvdoc-raw")]
    first = balanced_rows(records, 8, np.random.default_rng(71))
    second = balanced_rows(records, 8, np.random.default_rng(71))
    np.testing.assert_array_equal(first, second)
    assert sum(records[int(row)]["source_dataset"] == "doc3d" for row in first) == 4

    with pytest.raises(ValueError, match="even"):
        balanced_rows(records, 3, np.random.default_rng())

    with pytest.raises(ValueError, match="Both permitted"):
        balanced_rows(records[:2], 2, np.random.default_rng())


def test_interrupted_training_replays_optimizer_rng_and_weights(tmp_path, monkeypatch):
    cache = tiny_cache(tmp_path, monkeypatch)
    options = dict(
        steps=6, batch=2, channels=8, hidden=16, device="cpu", checkpoint_every=2
    )
    uninterrupted = train(cache, tmp_path / "full", **options)
    paused = train(cache, tmp_path / "resumed", max_steps=3, **options)
    assert not paused["complete"] and paused["completed_steps"] == 3
    assert not (tmp_path / "resumed/summary.json").exists()
    resumed = train(cache, tmp_path / "resumed", resume=True, **options)
    direct, direct_payload = load_model(tmp_path / "full/last.pt")
    recovered, recovered_payload = load_model(tmp_path / "resumed/last.pt")
    assert parameter_hash(direct) == parameter_hash(recovered)
    assert direct_payload["numpy_rng_json"] == recovered_payload["numpy_rng_json"]
    assert direct_payload["seen_training_ids"] == recovered_payload["seen_training_ids"]
    assert uninterrupted["identity"] == resumed["identity"]
    assert resumed["complete"] and resumed["completed_steps"] == 6
    assert resumed["training_validation_capture_overlap"] == 0
    assert not resumed["qualifies_scanner_accuracy"]

    with pytest.raises(FileExistsError, match="existing trial"):
        train(cache, tmp_path / "resumed", resume=True, **options)


def test_changed_identity_cannot_resume_or_overwrite_existing_trial(
    tmp_path, monkeypatch
):
    cache = tiny_cache(tmp_path, monkeypatch)
    output = tmp_path / "trial"
    options = dict(steps=6, batch=2, channels=8, hidden=16, device="cpu")
    train(cache, output, max_steps=2, **options)
    before = (output / "last.pt").read_bytes()

    with pytest.raises(ValueError, match="identity differs"):
        train(cache, output, resume=True, seed=91, **options)

    with pytest.raises(FileExistsError, match="existing trial"):
        train(cache, output, **options)

    assert (output / "last.pt").read_bytes() == before
    assert json.loads((output / "identity.json").read_text())["seed"] == 21317


def test_unknown_checkpoint_schema_is_rejected_before_loading_parameters(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"schema": "wrong"}, checkpoint)

    with pytest.raises(ValueError, match="Unknown"):
        load_model(checkpoint)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_cache_training_and_checkpoint_replay(tmp_path, monkeypatch):
    cache = tiny_cache(tmp_path, monkeypatch)
    output = tmp_path / "cuda"
    summary = train(
        cache, output, steps=2, batch=2, channels=8, hidden=16, device="cuda"
    )
    model, payload = load_model(output / "last.pt", device="cuda")
    assert summary["complete"] and payload["step"] == 2
    assert next(model.parameters()).is_cuda
    assert summary["resources"]["peak_cuda_allocated_bytes"] > 0
