"""Deterministic matched initialization, transfer provenance and work guards."""

from dataclasses import asdict

import pytest
import torch

from oneshotscan.evaluation.masked_page_training import (
    fingerprint,
    learning_rate,
    prepare_model,
    train,
)
from oneshotscan.geometry.masked_page import MaskedPageConfig, MaskedPagePretrainer


def config():
    return MaskedPageConfig(
        input_edge=64,
        patch_edge=8,
        width=32,
        encoder_depth=1,
        heads=4,
        chart_depth=1,
        reconstruction_width=32,
        reconstruction_depth=1,
        grid_rows=13,
        grid_cols=9,
    )


def test_transfer_changes_only_the_pretrained_encoder_and_preserves_fresh_head(
    tmp_path,
):
    torch.manual_seed(31)
    pretrained = MaskedPagePretrainer(config())
    checkpoint = tmp_path / "pretrained.pt"
    torch.save(
        {
            "schema": "oneshotscan-masked-page-pretraining-v1",
            "configuration": asdict(config()),
            "encoder_state_dict": pretrained.encoder.state_dict(),
            "identity": {"manifest_sha256": "expected"},
        },
        checkpoint,
    )
    torch.manual_seed(41)
    control, initial = prepare_model(
        config(), phase="geometry", manifest_hash="expected"
    )
    torch.manual_seed(41)
    treatment, transferred = prepare_model(
        config(),
        phase="geometry",
        manifest_hash="expected",
        encoder_checkpoint=checkpoint,
    )
    assert initial["before_transfer"] == transferred["before_transfer"]
    assert initial["after_transfer"] != transferred["after_transfer"]

    for name, value in control.state_dict().items():
        if not name.startswith("encoder."):
            torch.testing.assert_close(
                value, treatment.state_dict()[name], atol=0, rtol=0
            )

    assert transferred["after_transfer"] == fingerprint(pretrained.encoder.state_dict())


def test_encoder_from_a_different_training_manifest_is_rejected(tmp_path):
    pretrained = MaskedPagePretrainer(config())
    checkpoint = tmp_path / "pretrained.pt"
    torch.save(
        {
            "schema": "oneshotscan-masked-page-pretraining-v1",
            "configuration": asdict(config()),
            "encoder_state_dict": pretrained.encoder.state_dict(),
            "identity": {"manifest_sha256": "different"},
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="manifests differ"):
        prepare_model(
            config(),
            phase="geometry",
            manifest_hash="expected",
            encoder_checkpoint=checkpoint,
        )


def test_invalid_work_or_replaying_existing_outputs_is_rejected_before_loading_data(
    tmp_path,
):
    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(ValueError, match="resume explicitly"):
        train("missing.json", output, phase="geometry")

    with pytest.raises(ValueError, match="random weights"):
        train("missing.json", output, phase="pretrain", encoder_checkpoint="wrong.pt")

    with pytest.raises(ValueError, match="positive work"):
        train("missing.json", output, phase="geometry", steps=0)


def test_learning_rate_has_warmup_and_reaches_the_prescribed_final_value():
    values = [learning_rate(step, 10000) for step in range(1, 10001)]
    assert values[0] < values[499]
    assert values[499] == pytest.approx(2e-4)
    assert values[-1] == pytest.approx(2e-5)
    assert all(value > 0 for value in values)


@pytest.fixture
def synthetic_training(monkeypatch, tmp_path):
    import numpy as np
    import oneshotscan.evaluation.masked_page_training as training

    entries = [
        {
            "id": f"{source}-{index}",
            "source_dataset": source,
            "split": "train",
            "native_rgb_hw": [32, 32],
        }
        for source in ("doc3d", "uvdoc-raw")
        for index in range(4)
    ]
    tiny = MaskedPageConfig(
        input_edge=32,
        patch_edge=8,
        width=16,
        encoder_depth=1,
        heads=4,
        chart_depth=1,
        reconstruction_width=16,
        reconstruction_depth=1,
        grid_rows=9,
        grid_cols=9,
    )

    class Pages:
        def __init__(self, manifest, split, seed):
            assert split == "train"
            self.entries = entries

    class Pairs:
        interrupt = False
        invalid_geometry = False

        def __init__(self, pages, **kwargs):
            self.entries = pages.entries

        def pair(self, index, step, *, intervene):
            assert not intervene

            if self.interrupt and step == 253:
                raise RuntimeError("Simulated worker interruption")

            rng = np.random.default_rng([index, step])
            pixels = rng.random((2, 3, 32, 32), dtype=np.float32)
            v, u = np.meshgrid(
                np.linspace(0, 1, 9), np.linspace(0, 1, 9), indexing="ij"
            )
            target = (0.15 + 0.7 * np.stack((u, v))).astype(np.float32)
            aspect = np.float32(0.1)

            if self.invalid_geometry:
                target[:] = np.nan
                aspect = np.float32(np.nan)

            return {
                "id": self.entries[index]["id"],
                "rgb": pixels,
                "xy_unit": target,
                "log_aspect": aspect,
            }

    monkeypatch.setattr(training, "training_entries", lambda manifest: entries)
    monkeypatch.setattr(training, "RGBPages", Pages)
    monkeypatch.setattr(training, "CounterfactualPairs", Pairs)
    monkeypatch.setattr(training, "MaskedPageConfig", lambda input_edge: tiny)
    monkeypatch.setattr(training, "source_hashes", lambda: {"synthetic": "fixture"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    return manifest, Pairs


def test_real_cpu_training_and_atomic_resume_match_uninterrupted_parameters(
    synthetic_training, tmp_path
):
    import json

    manifest, pairs = synthetic_training
    reference = tmp_path / "reference"
    resumed = tmp_path / "resumed"
    work = dict(phase="geometry", steps=260, groups=1, seed=47, device="cpu")
    train(manifest, reference, **work)
    pairs.interrupt = True

    with pytest.raises(RuntimeError, match="Simulated worker interruption"):
        train(manifest, resumed, **work)

    partial = torch.load(resumed / "last.pt", weights_only=True)
    assert partial["step"] == 250
    assert not (resumed / "summary.json").exists()
    pairs.interrupt = False
    summary = train(manifest, resumed, resume=True, **work)
    expected = torch.load(reference / "last.pt", weights_only=True)
    actual = torch.load(resumed / "last.pt", weights_only=True)
    assert summary["completed_steps"] == 260
    assert actual["identity"] == expected["identity"]

    for name, value in expected["state_dict"].items():
        torch.testing.assert_close(value, actual["state_dict"][name], atol=0, rtol=0)

    assert fingerprint(actual["state_dict"]) == fingerprint(expected["state_dict"])
    saved = json.loads((resumed / "summary.json").read_text())
    assert saved["checkpoint_sha256"] == summary["checkpoint_sha256"]
    assert not list(resumed.glob("*.tmp"))

    with pytest.raises(ValueError, match="Completed training"):
        train(manifest, resumed, resume=True, **work)


def test_masked_pretraining_does_not_use_geometry_targets(synthetic_training, tmp_path):
    manifest, pairs = synthetic_training
    pairs.invalid_geometry = True
    output = tmp_path / "pretraining"
    summary = train(
        manifest,
        output,
        phase="pretrain",
        steps=2,
        groups=1,
        seed=43,
        device="cpu",
    )
    assert summary["complete"]
    assert summary["final_training_minibatch"]["loss"] > 0
    assert not summary["qualifies_native_accuracy"]
    payload = torch.load(output / "last.pt", weights_only=True)
    assert payload["schema"] == "oneshotscan-masked-page-pretraining-v1"
    assert "encoder_state_dict" in payload
