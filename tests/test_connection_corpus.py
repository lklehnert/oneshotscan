"""Provenance and lifecycle checks for full-corpus connection training."""

import copy
import json

import numpy as np
import pytest
import torch

from oneshotscan.evaluation import connection_corpus as implementation
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.geometry.connection_rgb import ConnectionRGBConfig


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    config = ConnectionRGBConfig(input_edge=128)
    field = 0.15 + 0.7 * unit_lattice(config.grid_hw)
    field[..., 0] += 0.02 * field[..., 1] ** 2
    fields = np.stack((field, field * [0.95, 1.0])).astype(np.float32)
    payload = {
        "samples": [
            {"id": "doc", "split": "train", "source_dataset": "doc3d", "sha256": "a"},
            {
                "id": "uv",
                "split": "train",
                "source_dataset": "uvdoc-raw",
                "sha256": "b",
            },
            {
                "id": "heldout",
                "split": "validation",
                "source_dataset": "uvdoc-raw",
                "sha256": "c",
            },
        ]
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    cache = tmp_path / "cache"
    cache.mkdir()
    report = {
        "identity": {
            "manifest_sha256": implementation.stream_hash(manifest),
            "training_ids": ["doc", "uv"],
            "validation_ids": ["heldout"],
            "configuration": {"image_edge": 128, "grid_hw": [33, 25]},
        },
        "captures": 2,
        "training_captures_by_source": {"doc3d": 1, "uvdoc-raw": 1},
        "records": [
            {
                "row": row,
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "prepared_sample_sha256": entry["sha256"],
            }
            for row, entry in enumerate(payload["samples"][:2])
        ],
    }
    (cache / "report.json").write_text(json.dumps(report))
    images = np.random.default_rng(719).integers(
        0, 256, (2, 3, 128, 128), dtype=np.uint8
    )
    images.flags.writeable = False
    arrays = {
        "images": images,
        "targets": fields.reshape(2, -1, 2),
        "log_aspect": np.zeros(2, dtype=np.float32),
    }
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload)
    monkeypatch.setattr(implementation, "load_cache", lambda path: (report, arrays))
    return cache, manifest, report, arrays, config


def test_reuses_read_only_rgb_and_encodes_all_training_rows(corpus):
    cache, manifest, report, arrays, config = corpus
    loaded, images, tensors = implementation.load_training(cache, manifest, config)
    assert loaded is report
    assert images is arrays["images"]
    assert images.flags.writeable is False
    assert tensors["encoded"].shape == (2, 33, 25, 3, 2)
    assert all(torch.isfinite(values).all() for values in tensors.values())
    np.testing.assert_array_equal(
        tensors["fields"].numpy().reshape(2, -1, 2), arrays["targets"]
    )


@pytest.mark.parametrize("field", ["manifest_sha256", "training_ids", "validation_ids"])
def test_changed_identity_is_rejected_before_training(corpus, field):
    cache, manifest, report, arrays, config = corpus
    report["identity"][field] = "changed" if field == "manifest_sha256" else ["foreign"]

    with pytest.raises(ValueError, match="provenance"):
        implementation.load_training(cache, manifest, config)


def test_wrong_row_source_is_rejected(corpus):
    cache, manifest, report, arrays, config = corpus
    report["records"][0]["source_dataset"] = "another-source"

    with pytest.raises(ValueError, match="cached row"):
        implementation.load_training(cache, manifest, config)


def test_ill_conditioned_jacobian_stops_instead_of_omitting_capture(corpus):
    cache, manifest, report, arrays, config = corpus
    arrays["targets"][1] = 0

    with pytest.raises(ValueError, match="row 1; no row was excluded"):
        implementation.load_training(cache, manifest, config)


@pytest.mark.parametrize("mode", ["connection", "coordinate-control"])
def test_real_cpu_training_saves_rgb_only_model_and_rejects_completed_resume(
    corpus, tmp_path, mode
):
    cache, manifest, report, arrays, config = corpus
    output = tmp_path / mode
    summary = implementation.train(
        cache,
        manifest,
        output,
        mode=mode,
        steps=2,
        batch=2,
        input_edge=128,
        device="cpu",
    )
    assert summary["completed_steps"] == 2
    assert summary["qualifies_scanner_accuracy"] is False
    assert summary["seen_training_ids_by_source"] == {"doc3d": 1, "uvdoc-raw": 1}
    saved = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    assert saved["step"] == 2
    assert summary["model_sha256"] == implementation.stream_hash(output / "model.pt")
    assert summary["identity"]["initialization"].startswith("from scratch")

    with pytest.raises(ValueError, match="complete"):
        implementation.train(
            cache,
            manifest,
            output,
            mode=mode,
            steps=2,
            batch=2,
            input_edge=128,
            device="cpu",
            resume=True,
        )


def test_matching_incomplete_resume_is_bit_exact_with_uninterrupted_run(
    corpus, tmp_path
):
    cache, manifest, report, arrays, config = corpus
    first = tmp_path / "first"
    implementation.train(
        cache, manifest, first, steps=2, batch=2, input_edge=128, device="cpu"
    )
    completed = torch.load(first / "last.pt", map_location="cpu", weights_only=True)
    second = tmp_path / "second"
    second.mkdir()
    partial = copy.deepcopy(completed)
    partial["step"] = 1
    # Recreate the exact first update with the same two-step schedule.
    torch.manual_seed(30217)
    model = implementation.ConnectionRGB(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    _, images, targets = implementation.load_training(cache, manifest, config)
    indices = np.random.default_rng(30217 + 104729).integers(0, len(images), size=2)
    pixels = torch.tensor(images[indices].copy(), dtype=torch.float32) / 255
    labels = {name: values[indices] for name, values in targets.items()}

    for group in optimizer.param_groups:
        group["lr"] = 1e-5 + 0.5 * (3e-4 - 1e-5)

    loss, _ = implementation.objective(model(pixels), labels, config)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    partial["model"] = model.state_dict()
    partial["optimizer"] = optimizer.state_dict()
    torch.save(partial, second / "last.pt")
    implementation.train(
        cache,
        manifest,
        second,
        steps=2,
        batch=2,
        input_edge=128,
        device="cpu",
        resume=True,
    )
    resumed = torch.load(second / "last.pt", map_location="cpu", weights_only=True)

    for name, value in completed["model"].items():
        torch.testing.assert_close(value, resumed["model"][name], rtol=0, atol=0)
