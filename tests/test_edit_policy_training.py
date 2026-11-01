"""Synthetic lifecycle tests for the closed-loop policy training control."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.edit_policy_training import (
    focused_reward_loss,
    load_fixed_data,
    parameter_hash,
    prepare,
    select_fixed_payload,
    train,
    training_update,
)
from oneshotscan.geometry.edit_mdp import frame_map
from oneshotscan.geometry.edit_policy import EditPolicyConfig, EditValuePolicy


def make_synthetic_cache(folder):
    folder.mkdir()
    configuration = EditPolicyConfig(
        grid_hw=(3, 3), levels=((2, 2), (3, 3)), image_edge=32, channels=8
    )
    rng = np.random.default_rng(88)
    images = rng.uniform(0.1, 0.9, (8, 3, 32, 32)).astype(np.float32)
    target = frame_map(configuration.grid_hw) * 0.8 + [25, 60]
    targets = np.repeat(target[None], 8, axis=0).astype(np.float32)
    aspects = np.full(8, 0.1, dtype=np.float32)
    arrays_path = folder / "fixed-compositions.npz"
    np.savez_compressed(arrays_path, images=images, targets=targets, log_aspect=aspects)
    identifiers = [f"synthetic-test-{index}" for index in range(8)]
    report = {
        "scope": "synthetic software test; no dataset or scanner accuracy claim",
        "selected_ids": identifiers,
        "arrays_sha256": file_hash(arrays_path),
        "configuration": configuration.to_dict(),
    }
    (folder / "report.json").write_text(json.dumps(report))
    return configuration


def make_chains(policy, batch, device):
    initial = torch.tensor(
        frame_map(policy.config.grid_hw), dtype=torch.float32, device=device
    )
    return {
        "ids": torch.arange(batch, device=device) % 8,
        "mapping": initial[None].expand(batch, -1, -1).clone(),
        "aspect": torch.zeros(batch, device=device),
        "age": torch.zeros(batch, device=device, dtype=torch.long),
        "amplitude": torch.full((batch,), 32.0, device=device),
    }


def test_fixed_arrays_are_verified_before_loading(tmp_path):
    folder = tmp_path / "cache"
    make_synthetic_cache(folder)
    report, values = load_fixed_data(folder, "cpu")
    assert len(report["selected_ids"]) == 8
    assert values[0].shape == (8, 3, 32, 32)

    with (folder / "fixed-compositions.npz").open("ab") as stream:
        stream.write(b"changed")

    with pytest.raises(ValueError, match="differ from their receipt"):
        load_fixed_data(folder, "cpu")


def test_reward_regression_includes_currently_overestimated_actions():
    predicted = torch.zeros(2, 100, requires_grad=True)
    expected = torch.zeros_like(predicted)

    with torch.no_grad():
        predicted[:, 63] = 3

    loss = focused_reward_loss(predicted, expected)
    loss.backward()
    assert torch.isfinite(loss)
    assert (predicted.grad[:, 63] > 0).all()


def test_training_update_changes_policy_and_keeps_target_gradients_absent():
    torch.manual_seed(281)
    configuration = EditPolicyConfig(
        grid_hw=(3, 3), levels=((2, 2), (3, 3)), image_edge=32, channels=8
    )
    policy = EditValuePolicy(configuration)
    target_policy = deepcopy(policy).eval()
    images = torch.rand(8, 3, 32, 32)
    targets = torch.tensor(frame_map((3, 3)), dtype=torch.float32)[None].repeat(8, 1, 1)
    targets = targets * 0.8 + 20
    aspects = torch.zeros(8)
    chains = make_chains(policy, 4, "cpu")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0002)
    before = parameter_hash(policy)
    measured = training_update(
        policy, target_policy, optimizer, images, targets, aspects, chains
    )
    assert np.isfinite(list(measured.values())).all()
    assert parameter_hash(policy) != before
    assert all(parameter.grad is None for parameter in target_policy.parameters())
    assert chains["mapping"].shape == (4, 9, 2)


def test_training_checkpoint_and_completed_run_guard(tmp_path):
    data, output = tmp_path / "data", tmp_path / "trial"
    make_synthetic_cache(data)
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        summary = train(
            data, output, steps=2, batch=2, seed=73, device="cpu", rollout_budget=1
        )
        checkpoint = torch.load(output / "last.pt", weights_only=True)
        assert checkpoint["step"] == 2
        assert summary["complete"] is True
        assert summary["qualifies_scanner_accuracy"] is False
        assert (
            summary["free_running_training_control"]["qualifies_scanner_accuracy"]
            is False
        )
        assert checkpoint["identity"] == summary["identity"]
        assert checkpoint["identity"]["initial_parameter_sha256"]

        with pytest.raises(ValueError, match="completed training control"):
            train(
                data,
                output,
                steps=2,
                batch=2,
                seed=73,
                device="cpu",
                rollout_budget=1,
                resume=True,
            )
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize(
    "arguments", [{"steps": 0}, {"batch": 0}, {"rollout_budget": 0}]
)
def test_invalid_budgets_fail_before_any_data_access(tmp_path, arguments):
    with pytest.raises(ValueError, match="must be positive"):
        train(tmp_path / "absent", tmp_path / "absent-output", **arguments)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_temporal_update_is_finite_and_deterministic(tmp_path):
    data = tmp_path / "cuda-cache"
    configuration = make_synthetic_cache(data)
    _, (images, targets, aspects) = load_fixed_data(data, "cuda")
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(9)

    try:
        policy = EditValuePolicy(configuration).cuda()
        target_policy = deepcopy(policy).eval()
        chains = make_chains(policy, 4, "cuda")
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0002)
        measured = training_update(
            policy, target_policy, optimizer, images, targets, aspects, chains
        )
        assert np.isfinite(list(measured.values())).all()
        assert all(parameter.grad is None for parameter in target_policy.parameters())
    finally:
        torch.use_deterministic_algorithms(previous)


def selection_payload():
    samples = [
        {
            "id": f"{source}-{index}",
            "source_dataset": source,
            "split": "train",
            "path": f"{source}-{index}.npz",
        }
        for source in ("doc3d", "uvdoc-raw")
        for index in range(6)
    ]
    textures = [
        {"split": "train", "path": f"texture-{index}.png", "sha256": str(index)}
        for index in range(20)
    ]
    textures.append({"split": "validation", "path": "held-out.png", "sha256": "held"})
    return {"samples": samples, "textures": textures}


def test_selection_bounds_texture_loading_and_preserves_original_payload(
    tmp_path, monkeypatch
):
    import oneshotscan.evaluation.edit_policy_training as implementation

    original = selection_payload()

    for entry in original["samples"]:
        (tmp_path / entry["path"]).write_bytes(b"synthetic selection fixture")

    for entry in original["textures"]:
        texture_path = tmp_path / entry["path"]
        texture_path.write_bytes(b"synthetic texture fixture")
        entry.update(path=str(texture_path), sha256=file_hash(texture_path))

    before = deepcopy(original)
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: original)
    selected, subset = select_fixed_payload(tmp_path / "manifest.json", seed=31)
    repeated, second_subset = select_fixed_payload(tmp_path / "manifest.json", seed=31)
    assert original == before
    assert len(selected) == len({entry["id"] for entry in selected}) == 8
    assert sum(entry["source_dataset"] == "doc3d" for entry in selected) == 4
    assert sum(entry["source_dataset"] == "uvdoc-raw" for entry in selected) == 4
    assert len(subset["textures"]) == 8
    assert all(entry["split"] == "train" for entry in subset["textures"])
    assert repeated == selected and second_subset == subset


def test_selection_accepts_verified_external_texture_paths(tmp_path, monkeypatch):
    import oneshotscan.evaluation.edit_policy_training as implementation

    dataset = tmp_path / "dataset"
    textures = tmp_path / "external-textures"
    dataset.mkdir()
    textures.mkdir()
    payload = selection_payload()

    for entry in payload["samples"]:
        (dataset / entry["path"]).write_bytes(b"sample fixture")

    for entry in payload["textures"]:
        path = textures / entry["path"]
        path.write_bytes(b"texture fixture")
        entry.update(path=str(path), sha256=file_hash(path))

    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload)
    _, subset = select_fixed_payload(dataset / "manifest.json", seed=31)
    assert len(subset["textures"]) == 8
    assert all(Path(entry["path"]).parent == textures for entry in subset["textures"])
    changed = Path(subset["textures"][0]["path"])
    changed.write_bytes(b"tampered texture")

    with pytest.raises(ValueError, match="differs from its receipt"):
        select_fixed_payload(dataset / "manifest.json", seed=31)


def test_preparation_refuses_an_existing_manifest_before_reading_or_writing_data(
    tmp_path,
):
    manifest = tmp_path / "manifest.json"
    original = b"original manifest must remain unchanged"
    manifest.write_bytes(original)

    with pytest.raises(FileExistsError, match="New fixed-data"):
        prepare(manifest, manifest, tmp_path / "data")

    assert manifest.read_bytes() == original
    assert not (tmp_path / "data").exists()


def test_preparation_refuses_a_different_subset_root_before_data_access(tmp_path):
    with pytest.raises(ValueError, match="original dataset root"):
        prepare(
            tmp_path / "manifest.json",
            tmp_path / "different" / "subset.json",
            tmp_path / "data",
        )

    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "different").exists()
