"""Training provenance, split controls and completed-output protection."""

import json

import numpy as np
import pytest

from oneshotscan.evaluation.flat_density import (
    SCHEMA,
    file_hash,
    load_cache,
    source_hashes,
    split_training_ids,
    train,
    write_json,
)
from oneshotscan.geometry.flat_patch_density import FlatPatchDensity


def entries():
    return [
        {
            "id": f"{source}-{index}",
            "source_dataset": source,
            "split": "train",
        }
        for source in ("doc3d", "uvdoc-raw")
        for index in range(10)
    ] + [{"id": "dev", "source_dataset": "uvdoc-raw", "split": "validation"}]


def make_cache(path):
    path.mkdir()
    patches = (
        np.random.default_rng(7).uniform(0.2, 0.9, (12, 24, 24)).astype(np.float16)
    )
    holdout = np.arange(12) < 4
    np.savez_compressed(path / "patches.npz", patches=patches, holdout=holdout)
    metadata = {
        "schema": SCHEMA,
        "manifest_sha256": "synthetic-test-only",
        "sources": source_hashes(),
        "positive_patches": len(patches),
        "patches_sha256": file_hash(path / "patches.npz"),
        "development_used_for_training": False,
    }
    write_json(path / "metadata.json", metadata)
    return metadata


def test_internal_holdout_keeps_capture_ids_together_and_excludes_development():
    payload = entries()
    holdout = split_training_ids(payload, 34)
    assert holdout == split_training_ids(payload, 34)
    assert "dev" not in holdout
    assert len(holdout) == 4
    assert sum(capture.startswith("doc3d-") for capture in holdout) == 2
    assert sum(capture.startswith("uvdoc-raw-") for capture in holdout) == 2


@pytest.mark.parametrize("problem", ["external", "overlap", "duplicate"])
def test_unapproved_sources_and_capture_leakage_are_rejected(problem):
    payload = entries()

    if problem == "external":
        payload[0]["source_dataset"] = "external"
    elif problem == "overlap":
        payload[-1]["id"] = payload[0]["id"]
    else:
        payload[1]["id"] = payload[0]["id"]

    with pytest.raises(ValueError, match="disjoint approved"):
        split_training_ids(payload, 34)


def test_cache_rejects_modified_pixels_and_development_training(tmp_path):
    path = tmp_path / "cache"
    metadata = make_cache(path)
    pixels, holdout, observed = load_cache(path)
    assert pixels.shape == (12, 24, 24)
    assert holdout.sum() == 4
    assert observed == metadata
    metadata["development_used_for_training"] = True
    write_json(path / "metadata.json", metadata)

    with pytest.raises(ValueError, match="identity has changed"):
        load_cache(path)

    metadata["development_used_for_training"] = False
    write_json(path / "metadata.json", metadata)

    with (path / "patches.npz").open("ab") as stream:
        stream.write(b"changed")

    with pytest.raises(ValueError, match="identity has changed"):
        load_cache(path)


def test_training_saves_replayable_likelihood_and_rejects_completed_resume(tmp_path):
    cache = tmp_path / "cache"
    make_cache(cache)
    output = tmp_path / "trial"
    summary = train(cache, output, steps=3, batch=2, device="cpu", seed=51)
    assert summary["complete"] is True
    assert summary["completed_steps"] == 3
    assert summary["scope"].endswith("no RGB scanner accuracy")
    assert summary["checkpoint_sha256"] == file_hash(output / "best.pt")
    model, receipt = FlatPatchDensity.load(output / "best.pt")
    assert model.config.side == 24
    assert receipt["step"] == 3
    assert receipt["identity"] == json.loads((output / "identity.json").read_text())

    with pytest.raises(ValueError, match="specify resume"):
        train(cache, output, steps=3, batch=2, device="cpu", seed=51)

    with pytest.raises(ValueError, match="already completed"):
        train(cache, output, steps=3, batch=2, device="cpu", seed=51, resume=True)
