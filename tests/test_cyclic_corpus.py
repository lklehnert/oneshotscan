import json

import numpy as np
import pytest
import torch

from oneshotscan.evaluation import cyclic_corpus as implementation
from oneshotscan.geometry.cyclic_equivariance import CyclicConfig


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    payload = {
        "samples": [
            {
                "id": "doc",
                "split": "train",
                "source_dataset": "doc3d",
                "sha256": "a",
            },
            {
                "id": "uv",
                "split": "train",
                "source_dataset": "uvdoc-raw",
                "sha256": "b",
            },
            {
                "id": "held",
                "split": "validation",
                "source_dataset": "uvdoc-raw",
                "sha256": "c",
            },
        ]
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    records = [
        {
            "row": index,
            "id": identifier,
            "view": view,
            "source_dataset": "doc3d" if identifier == "doc" else "uvdoc-raw",
            "prepared_sample_sha256": "a" if identifier == "doc" else "b",
        }
        for index, (identifier, view) in enumerate(
            [("doc", 0), ("doc", 1), ("uv", 0), ("uv", 1)]
        )
    ]
    report = {
        "identity": {
            "manifest_sha256": implementation.stream_hash(manifest),
            "training_ids": ["doc", "uv"],
            "validation_ids": ["held"],
            "views_per_capture": 2,
            "configuration": {
                "image_edge": 64,
                "analysis_edge": 640,
                "grid_hw": [5, 5],
            },
        },
        "training_validation_capture_overlap": 0,
        "training_captures_by_source": {"doc3d": 1, "uvdoc-raw": 1},
        "rows": 4,
        "records": records,
    }
    v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
    field = 0.2 + 0.6 * np.stack((u, v), axis=-1)
    arrays = {
        "images": np.random.default_rng(31).integers(
            0, 256, (4, 3, 64, 64), dtype=np.uint8
        ),
        "targets": np.stack([field.reshape(-1, 2)] * 4),
        "log_aspect": np.full(4, np.log(0.75), dtype=np.float32),
    }
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "report.json").write_text(json.dumps(report))
    monkeypatch.setattr(
        implementation, "MANIFEST_SHA256", implementation.stream_hash(manifest)
    )
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload)
    monkeypatch.setattr(implementation, "load_cache", lambda path: (report, arrays))
    return cache, manifest, report, arrays, payload


def run(corpus, output, **kwargs):
    cache, manifest, *_ = corpus
    return implementation.train(
        cache,
        manifest,
        output,
        steps=2,
        batch=2,
        input_edge=65,
        grid_edge=9,
        device="cpu",
        **kwargs,
    )


def test_labels_use_endpoints_for_material_and_extents_for_source(corpus):
    cache, manifest, report, arrays, payload = corpus
    _, images, field, aspect = implementation.load_training(
        cache, manifest, CyclicConfig(input_edge=65, grid_edge=9)
    )
    assert images is arrays["images"]
    np.testing.assert_allclose(field[0, 0, 0], (np.array([0.2, 0.2]) * 639 + 0.5) / 640)
    np.testing.assert_allclose(
        field[0, -1, -1], (np.array([0.8, 0.8]) * 639 + 0.5) / 640
    )
    np.testing.assert_allclose(aspect, np.log(0.75))
    assert images.dtype == np.uint8


@pytest.mark.parametrize("defect", ["heldout", "missing", "duplicate", "frame", "nan"])
def test_provenance_coverage_and_nonfinite_targets_fail_closed(corpus, defect):
    cache, manifest, report, arrays, payload = corpus

    if defect == "heldout":
        report["records"][0]["id"] = "held"
    elif defect == "missing":
        report["records"].pop()
    elif defect == "duplicate":
        report["records"][1]["view"] = 0
    elif defect == "frame":
        report["identity"]["configuration"]["analysis_edge"] = 320
    else:
        arrays["targets"][0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        implementation.load_training(cache, manifest, CyclicConfig(input_edge=65))


@pytest.mark.parametrize("mode", ["cyclic", "conventional-control"])
def test_fresh_lifecycle_preserves_split_and_draw_identity(corpus, tmp_path, mode):
    output = tmp_path / mode
    summary = run(corpus, output, mode=mode)
    assert summary["complete"]
    assert summary["completed_steps"] == 2
    assert summary["qualifies_scanner_accuracy"] is False
    assert summary["seen_training_ids_by_source"] == {"doc3d": 1, "uvdoc-raw": 1}
    assert summary["identity"]["training_validation_capture_overlap"] == 0
    assert summary["model_sha256"] == implementation.stream_hash(output / "model.pt")
    assert (output / "last.pt").exists()

    with pytest.raises(FileExistsError):
        run(corpus, output, mode=mode)

    with pytest.raises(ValueError, match="completed"):
        run(corpus, output, mode=mode, resume=True)


def test_interrupted_resume_matches_uninterrupted_training(
    corpus, tmp_path, monkeypatch
):
    output = tmp_path / "interrupted"
    original_draw = implementation.balanced_draw

    def interrupted(pools, seed, step, batch):
        if step == 2:
            raise RuntimeError("simulated interruption")

        return original_draw(pools, seed, step, batch)

    monkeypatch.setattr(implementation, "balanced_draw", interrupted)

    with pytest.raises(RuntimeError, match="simulated"):
        run(corpus, output)

    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["step"] == 1
    monkeypatch.setattr(implementation, "balanced_draw", original_draw)
    resumed = run(corpus, output, resume=True)
    clean = run(corpus, tmp_path / "clean")
    assert resumed["draw_schedule_sha256"] == clean["draw_schedule_sha256"]
    left = torch.load(output / "model.pt", weights_only=True)
    right = torch.load(tmp_path / "clean/model.pt", weights_only=True)

    for name, value in left["state_dict"].items():
        torch.testing.assert_close(value, right["state_dict"][name], rtol=0, atol=0)


def test_paired_draws_balance_sources_and_have_a_fixed_hash():
    pools = [np.arange(8), np.arange(8, 20)]
    left = [implementation.balanced_draw(pools, 37, step, 4) for step in range(1, 11)]
    right = [implementation.balanced_draw(pools, 37, step, 4) for step in range(1, 11)]

    for (indices, turns), (other, other_turns) in zip(left, right):
        np.testing.assert_array_equal(indices, other)
        assert (indices[:2] < 8).all()
        assert (indices[2:] >= 8).all()
        assert 0 <= turns < 4
        assert turns == other_turns


@pytest.mark.parametrize("batch", [0, 1, 3, 18])
def test_invalid_batch_is_rejected_before_output_creation(corpus, tmp_path, batch):
    cache, manifest, *_ = corpus
    output = tmp_path / "bad"

    with pytest.raises(ValueError):
        implementation.train(cache, manifest, output, batch=batch, device="cpu")

    assert not output.exists()
