"""Real trainer recovery and source-pixel inference for appearance trials."""

import copy
import json

import numpy as np
import pytest
import torch

from oneshotscan.geometry import appearance_training as training
from oneshotscan.geometry.appearance_invariant_map import (
    AppearanceInvariantMap,
    AppearanceMapConfig,
    appearance_checkpoint,
    state_fingerprint,
)
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.appearance_scanner import AppearanceInvariantScanner


@pytest.fixture
def training_fixture(tmp_path, monkeypatch):
    entries = [
        {"id": f"{source}-{index}", "source_dataset": source, "split": "train"}
        for source in ("doc3d", "uvdoc-raw")
        for index in range(4)
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": entries}))
    configuration = AppearanceMapConfig(
        input_edge=128, grid_rows=13, grid_cols=9, base_channels=16
    )

    class TrainingPages:
        def __init__(self, path, split, *, seed):
            assert path == manifest
            assert split == "train"
            self.entries = copy.deepcopy(entries)

        def __len__(self):
            return len(self.entries)

    class DeterministicPairs:
        def __init__(self, pages, *, edge, seed, grid_hw):
            assert edge == 128
            self.entries = pages.entries
            self.seed = seed
            v, u = np.meshgrid(
                np.linspace(0, 1, grid_hw[0]),
                np.linspace(0, 1, grid_hw[1]),
                indexing="ij",
            )
            self.target = (0.2 + 0.6 * np.stack((u, v))).astype(np.float32)

        def pair(self, index, step, *, intervene):
            rng = np.random.default_rng([self.seed, index, step])
            rgb = rng.uniform(0.1, 0.9, (2, 3, 128, 128)).astype(np.float32)

            if intervene:
                rgb[1] *= 0.8

            return {
                "id": self.entries[index]["id"],
                "rgb": rgb,
                "xy_unit": self.target.copy(),
                "log_aspect": 0.0,
            }

    monkeypatch.setattr(
        "oneshotscan.data.rgb_data.load_rgb_manifest",
        lambda path: json.loads(path.read_text()),
    )
    monkeypatch.setattr("oneshotscan.data.rgb_data.RGBPages", TrainingPages)
    monkeypatch.setattr(training, "CounterfactualPairs", DeterministicPairs)
    monkeypatch.setattr(training, "AppearanceMapConfig", lambda **kw: configuration)
    monkeypatch.setattr(training, "source_hashes", lambda: {"fixture": "version-1"})
    monkeypatch.setattr(training, "CHECKPOINT_INTERVAL", 2)
    return manifest


def run_training(manifest, output, **kwargs):
    return training.train(
        manifest,
        output,
        arm="paired-invariance",
        steps=4,
        groups=2,
        seed=157,
        edge=128,
        device="cpu",
        **kwargs,
    )


def interrupt_after_saved_checkpoint(monkeypatch):
    original_schedule = training.scheduled_indices

    def interrupted_schedule(indices, step, groups, seed):
        if step == 3:
            raise InterruptedError("simulated preemption after atomic step-2 save")

        return original_schedule(indices, step, groups, seed)

    monkeypatch.setattr(training, "scheduled_indices", interrupted_schedule)
    return original_schedule


def assert_nested_equal(observed, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    elif isinstance(expected, dict):
        assert observed.keys() == expected.keys()

        for key, value in expected.items():
            assert_nested_equal(observed[key], value)
    elif isinstance(expected, (list, tuple)):
        assert len(observed) == len(expected)

        for observed_item, expected_item in zip(observed, expected, strict=True):
            assert_nested_equal(observed_item, expected_item)
    else:
        assert observed == expected


@pytest.mark.parametrize("fixed_eight", [False, True])
def test_real_trainer_resume_is_exact_after_interruption(
    training_fixture, tmp_path, monkeypatch, fixed_eight
):
    reference = run_training(
        training_fixture, tmp_path / "reference", fixed_eight=fixed_eight
    )
    output = tmp_path / "interrupted"
    original_schedule = interrupt_after_saved_checkpoint(monkeypatch)

    with pytest.raises(InterruptedError, match="simulated preemption"):
        run_training(training_fixture, output, fixed_eight=fixed_eight)

    checkpoint = torch.load(output / "last.pt", weights_only=True)
    assert checkpoint["step"] == 2
    assert not (output / "summary.json").exists()
    assert not (output / "last.pt.tmp").exists()
    monkeypatch.setattr(training, "scheduled_indices", original_schedule)
    resumed = run_training(
        training_fixture, output, fixed_eight=fixed_eight, resume=True
    )
    assert resumed["identity"] == reference["identity"]
    assert resumed["final_parameter_sha256"] == reference["final_parameter_sha256"]
    assert resumed["seen_training_ids"] == reference["seen_training_ids"]
    assert (
        resumed["fixed_training_analysis_px"] == reference["fixed_training_analysis_px"]
    )
    expected = torch.load(tmp_path / "reference" / "last.pt", weights_only=True)
    restored = torch.load(output / "last.pt", weights_only=True)
    assert_nested_equal(restored, expected)


@pytest.mark.parametrize("changed", ["source", "manifest", "device"])
def test_resume_rejects_changed_experiment_identity(
    training_fixture, tmp_path, monkeypatch, changed
):
    output = tmp_path / "interrupted"
    original_schedule = interrupt_after_saved_checkpoint(monkeypatch)

    with pytest.raises(InterruptedError):
        run_training(training_fixture, output)

    monkeypatch.setattr(training, "scheduled_indices", original_schedule)
    before = training.sha256(output / "last.pt")

    if changed == "source":
        monkeypatch.setattr(training, "source_hashes", lambda: {"fixture": "version-2"})
    elif changed == "manifest":
        training_fixture.write_text(training_fixture.read_text() + "\n")
    else:
        state = torch.load(output / "last.pt", weights_only=True)
        state["identity"]["device_type"] = "cuda"
        torch.save(state, output / "last.pt")
        before = training.sha256(output / "last.pt")

    with pytest.raises(ValueError, match="Resume identity differs"):
        run_training(training_fixture, output, resume=True)

    assert training.sha256(output / "last.pt") == before


def test_completed_or_existing_trials_require_explicit_handling(
    training_fixture, tmp_path
):
    output = tmp_path / "complete"
    summary = run_training(training_fixture, output)
    assert summary["complete"]
    assert not summary["qualifies_native_scanner_accuracy"]

    with pytest.raises(ValueError, match="request resume explicitly"):
        run_training(training_fixture, output)

    with pytest.raises(ValueError, match="already complete"):
        run_training(training_fixture, output, resume=True)


def test_capture_id_overlap_fails_before_output_creation(training_fixture, tmp_path):
    payload = json.loads(training_fixture.read_text())
    duplicated = dict(payload["samples"][0], split="validation")
    payload["samples"].append(duplicated)
    training_fixture.write_text(json.dumps(payload))
    output = tmp_path / "leaking"

    with pytest.raises(ValueError, match="overlap"):
        run_training(training_fixture, output)

    assert not output.exists()


@pytest.mark.parametrize("source_hw", [(120, 200), (200, 120)])
def test_rgb_only_checkpoint_scanner_replays_original_source_pixels(
    tmp_path, source_hw
):
    torch.manual_seed(97)
    model = AppearanceInvariantMap(
        AppearanceMapConfig(input_edge=128, grid_rows=13, grid_cols=9, base_channels=16)
    ).eval()
    checkpoint = tmp_path / "scanner.pt"
    torch.save(
        appearance_checkpoint(model, {"arm": "natural-control"}, step=0),
        checkpoint,
    )
    v, u = np.meshgrid(
        np.linspace(0, 1, source_hw[0]),
        np.linspace(0, 1, source_hw[1]),
        indexing="ij",
    )
    photo = np.stack((u, v, (u + v) / 2), -1).astype(np.float32)
    original = photo.copy()
    fingerprint = state_fingerprint(model)
    scanner = AppearanceInvariantScanner(checkpoint, maximum_output_edge=256)
    result = scanner.scan(photo)
    restoration = result["restoration"]
    replayed = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replayed.image, restoration.result.image)
    np.testing.assert_array_equal(replayed.valid, restoration.result.valid)
    np.testing.assert_array_equal(photo, original)
    assert state_fingerprint(scanner.model) == fingerprint
    assert result["grid"]["xy"].shape == (13, 9, 2)
    timings = result["diagnostics"]["timing_ms"]
    assert timings["geometry_total"] >= timings["geometry"] >= 0
    assert result["diagnostics"]["method"]["inference_input"] == (
        "ordinary unmarked RGB photograph only"
    )
    assert not scanner.receipt["boundary_model_used"]
    assert not scanner.receipt["frozen_coarse_map_used"]
    assert not scanner.receipt["final_boundary_refit"]
    assert np.isfinite(restoration.illumination).all()
    assert np.isfinite(restoration.corrected).all()
