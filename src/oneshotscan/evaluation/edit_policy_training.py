"""Training-only capacity controls for a new closed-loop source-map policy."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.rgb_data import RGBPages, file_hash, load_rgb_manifest, safe_path
from oneshotscan.geometry.edit_mdp import frame_map
from oneshotscan.geometry.edit_policy import (
    EditPolicyConfig,
    EditValuePolicy,
    rollout_policy,
)


AMPLITUDES = (32, 16, 8, 4, 2, 1, 0.5, 0.25)


def write_json(path, payload):
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = (
        "geometry/edit_mdp.py",
        "geometry/edit_policy.py",
        "evaluation/edit_policy_training.py",
        "data/fixed_training.py",
        "data/rgb_data.py",
    )
    return {name: file_hash(root / name) for name in names}


def parameter_hash(policy):
    digest = hashlib.sha256()

    for name, parameter in policy.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def select_fixed_payload(manifest, *, seed):
    manifest = Path(manifest)
    payload = load_rgb_manifest(manifest)
    rng = np.random.default_rng(seed)
    selected = []

    for source in ("doc3d", "uvdoc-raw"):
        candidates = [
            entry
            for entry in payload["samples"]
            if entry["split"] == "train" and entry["source_dataset"] == source
        ]

        if len(candidates) < 4:
            raise ValueError("Four training captures per source are required")

        indices = rng.choice(len(candidates), 4, replace=False)
        selected.extend(candidates[index].copy() for index in indices)

    validation_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }

    if {entry["id"] for entry in selected} & validation_ids:
        raise ValueError("Training and development identifiers overlap")

    textures = [entry for entry in payload["textures"] if entry["split"] == "train"]

    if len(textures) < 8:
        raise ValueError("The capacity control requires eight training textures")

    texture_indices = np.sort(rng.choice(len(textures), 8, replace=False))
    selected_textures = [textures[index].copy() for index in texture_indices]

    for entry in selected:
        safe_path(manifest.parent, entry["path"])

    # RGBPages records texture paths as absolute paths outside the sample root.
    for entry in selected_textures:
        texture_path = Path(entry["path"])

        if not texture_path.is_absolute() or not texture_path.is_file():
            raise ValueError("Training textures require existing absolute paths")

        if file_hash(texture_path) != entry["sha256"]:
            raise ValueError("A selected training texture differs from its receipt")

    subset = dict(payload)
    subset.update(samples=selected, textures=selected_textures)
    return selected, subset


def prepare(manifest, subset_manifest, output, *, seed=20357):
    output, subset_path = Path(output), Path(subset_manifest)

    if output.exists() or subset_path.exists():
        raise FileExistsError("New fixed-data and subset-manifest paths are required")

    if subset_path.parent.resolve() != Path(manifest).parent.resolve():
        raise ValueError("The subset manifest must retain the original dataset root")

    selected, subset = select_fixed_payload(manifest, seed=seed)
    write_json(subset_path, subset)
    pages = RGBPages(subset_path, "train", seed=seed)
    configuration = EditPolicyConfig()
    images, targets, aspects, records = [], [], [], []

    for index, entry in enumerate(pages.entries):
        photo, _, xy = pages.composition(index, isotropic_augmentation=True)
        target, aspect = canonical_target(xy, pages.samples[index]["xyz"])
        source_height, source_width = photo.shape[:2]
        scale = np.array(
            [
                (configuration.analysis_edge - 1) / (source_width - 1),
                (configuration.analysis_edge - 1) / (source_height - 1),
            ]
        )
        field = torch.from_numpy(np.asarray(target * scale, dtype=np.float64))
        field = F.interpolate(
            field.permute(2, 0, 1)[None],
            size=configuration.grid_hw,
            mode="bilinear",
            align_corners=True,
        )[0].permute(1, 2, 0)
        overview = cv2.resize(
            photo,
            (configuration.image_edge, configuration.image_edge),
            interpolation=cv2.INTER_AREA,
        )
        images.append(overview.transpose(2, 0, 1))
        targets.append(field.numpy().reshape(-1, 2))
        aspects.append(math.log(aspect))
        records.append(
            {
                "id": entry["id"],
                "source_dataset": entry["source_dataset"],
                "source_npz_sha256": entry["sha256"],
                "composition_hw": list(photo.shape[:2]),
                "composition_rgb_float_sha256": hashlib.sha256(
                    photo.tobytes()
                ).hexdigest(),
            }
        )

    output.mkdir(parents=True)
    arrays_path = output / "fixed-compositions.npz"
    np.savez_compressed(
        arrays_path,
        images=np.asarray(images, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        log_aspect=np.asarray(aspects, dtype=np.float32),
    )
    report = {
        "schema": "oneshotscan-edit-policy-fixed-data-v1",
        "scope": "eight frozen training captures; no development accuracy",
        "selection_unit": "four distinct capture IDs per source",
        "texture_pool_size": len(pages.textures),
        "texture_selection": "eight deterministically selected training textures",
        "texture_sha256": [entry["sha256"] for entry in pages.textures],
        "manifest": str(Path(manifest).resolve()),
        "manifest_sha256": file_hash(manifest),
        "subset_manifest": str(Path(subset_manifest).resolve()),
        "subset_manifest_sha256": file_hash(subset_manifest),
        "configuration": configuration.to_dict(),
        "seed": seed,
        "arrays_sha256": file_hash(arrays_path),
        "selected_ids": [entry["id"] for entry in selected],
        "captures": records,
        "sources": source_identity(),
        "target_units": "pixels in a square 640 analysis frame",
    }
    write_json(output / "report.json", report)
    print("PREPARED", arrays_path, flush=True)
    return report


def load_fixed_data(data, device):
    data = Path(data)
    report = json.loads((data / "report.json").read_text())
    arrays_path = data / "fixed-compositions.npz"

    if file_hash(arrays_path) != report["arrays_sha256"]:
        raise ValueError("The fixed training arrays differ from their receipt")

    with np.load(arrays_path, allow_pickle=False) as arrays:
        values = [
            torch.from_numpy(arrays[name].copy()).to(device)
            for name in ("images", "targets", "log_aspect")
        ]

    if not all(torch.isfinite(value).all() for value in values):
        raise ValueError("Fixed training arrays must be finite")

    if len(values[0]) != 8 or len(set(report["selected_ids"])) != 8:
        raise ValueError(
            "The capacity control requires eight distinct training captures"
        )

    return report, values


def random_training_states(policy, target, target_aspect, step):
    batch, nodes, _ = target.shape
    basis_index = torch.randint(len(policy.basis), (batch, 4), device=target.device)
    coefficients = torch.randn(batch, 4, 2, device=target.device)
    coefficients *= step[:, None, None] * 3
    displacement = torch.einsum("bkn,bkc->bnc", policy.basis[basis_index], coefficients)
    mapping = target + displacement
    aspect = target_aspect + torch.randn_like(target_aspect) * step / (
        policy.config.analysis_edge - 1
    )
    initial = torch.as_tensor(
        frame_map(policy.config.grid_hw, policy.config.analysis_edge),
        dtype=target.dtype,
        device=target.device,
    )[None].expand(batch, -1, -1)
    mode = torch.rand(batch, device=target.device)
    fraction = torch.rand(batch, 1, 1, device=target.device)
    mixed = initial * fraction + target * (1 - fraction)
    mapping = torch.where((mode < 0.2)[:, None, None], initial, mapping)
    mapping = torch.where(((mode >= 0.2) & (mode < 0.4))[:, None, None], mixed, mapping)
    aspect = torch.where(mode < 0.2, torch.zeros_like(aspect), aspect)
    return mapping.reshape(batch, nodes, 2), aspect


def focused_reward_loss(predicted, rewards):
    count = min(16, rewards.shape[1])
    top = rewards.topk(count, dim=-1).indices
    bottom = (-rewards).topk(count, dim=-1).indices
    predicted_top = predicted.detach().topk(count, dim=-1).indices
    random = torch.randint(
        rewards.shape[1], (len(rewards), count), device=rewards.device
    )
    selected = torch.cat((top, bottom, predicted_top, random), dim=-1)
    actual = predicted.gather(1, selected)
    expected = rewards.gather(1, selected)
    return F.smooth_l1_loss(actual, expected)


def training_update(
    policy, target_policy, optimizer, images, targets, aspects, chains, *, gamma=0.8
):
    batch = len(chains["ids"])
    device = images.device
    use_chain = torch.rand(batch, device=device) < 0.5
    random_ids = torch.randint(len(images), (batch,), device=device)
    indices = torch.where(use_chain, chains["ids"], random_ids)
    selected_images, target, target_aspect = (
        images[indices],
        targets[indices],
        aspects[indices],
    )
    amplitudes = images.new_tensor(AMPLITUDES)
    step = amplitudes[torch.randint(len(amplitudes), (batch,), device=device)]
    step = torch.where(use_chain, chains["amplitude"], step)
    mapping, aspect = random_training_states(policy, target, target_aspect, step)
    mapping = torch.where(use_chain[:, None, None], chains["mapping"], mapping)
    aspect = torch.where(use_chain, chains["aspect"], aspect)
    exact_rewards, _ = policy.training_rewards(
        mapping, target, aspect, target_aspect, step
    )
    rewards = exact_rewards.clamp(-2, 1)
    predicted_rewards, values = policy(selected_images, mapping, aspect, step)
    reward_loss = focused_reward_loss(predicted_rewards, rewards)
    immediate_best = rewards.argmax(dim=-1)
    ranking_loss = F.cross_entropy(predicted_rewards * 20, immediate_best)
    selector = torch.rand(batch, device=device)
    random_actions = torch.randint(policy.action_count, (batch,), device=device)
    selected_action = torch.where(
        selector < 0.4, immediate_best, values.detach().argmax(dim=-1)
    )
    selected_action = torch.where(selector > 0.8, random_actions, selected_action)
    next_mapping, next_aspect = policy.apply_actions(
        mapping, aspect, selected_action, step
    )

    with torch.no_grad():
        _, next_values = target_policy(selected_images, next_mapping, next_aspect, step)
        _, next_error = policy.training_rewards(
            next_mapping, target, next_aspect, target_aspect, step
        )
        terminal = (selected_action == policy.stop_action) | (next_error < 1e-6)
        returns = rewards.gather(1, selected_action[:, None]).squeeze(1)
        returns += gamma * (~terminal) * next_values.max(dim=-1).values.clamp(0, 5)
        returns = torch.where(selected_action == policy.stop_action, 0, returns)

    temporal_loss = F.smooth_l1_loss(
        values.gather(1, selected_action[:, None]).squeeze(1), returns
    )
    loss = reward_loss + temporal_loss + 0.05 * ranking_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), 10, error_if_nonfinite=True
    )
    optimizer.step()

    with torch.no_grad():
        # Only executed chain transitions persist; other random states are auxiliary.
        chains["mapping"] = torch.where(
            use_chain[:, None, None], next_mapping, chains["mapping"]
        )
        chains["aspect"] = torch.where(use_chain, next_aspect, chains["aspect"])
        chains["age"] += use_chain
        reset = use_chain & (
            (selected_action == policy.stop_action) | (chains["age"] >= 256)
        )
        reset_ids = torch.randint(len(images), (batch,), device=device)
        chains["ids"] = torch.where(reset, reset_ids, chains["ids"])
        initial = torch.as_tensor(
            frame_map(policy.config.grid_hw, policy.config.analysis_edge),
            dtype=images.dtype,
            device=device,
        )
        chains["mapping"] = torch.where(
            reset[:, None, None], initial[None], chains["mapping"]
        )
        chains["aspect"] = torch.where(reset, 0, chains["aspect"])
        chains["age"] = torch.where(reset, 0, chains["age"])
        reset_amplitude = amplitudes[
            torch.randint(len(amplitudes), (batch,), device=device)
        ]
        chains["amplitude"] = torch.where(reset, reset_amplitude, chains["amplitude"])
        best_selected_reward = exact_rewards.gather(
            1, values.detach().argmax(dim=-1)[:, None]
        )

    return {
        "loss": float(loss.detach()),
        "reward_regression": float(reward_loss.detach()),
        "temporal_difference": float(temporal_loss.detach()),
        "immediate_action_classification": float(ranking_loss.detach()),
        "gradient_norm_before_clip": float(gradient_norm),
        "greedy_action_positive_reward_fraction": float(
            (best_selected_reward > 0).float().mean()
        ),
        "greedy_relative_reward_mean": float(best_selected_reward.mean()),
    }


def save_checkpoint(path, policy, target_policy, optimizer, identity, chains, step):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": "oneshotscan-edit-policy-checkpoint-v1",
            "identity": identity,
            "configuration": policy.config.to_dict(),
            "state_dict": policy.state_dict(),
            "target_state_dict": target_policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "chains": chains,
            "step": step,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
        },
        temporary,
    )
    os.replace(temporary, path)


@torch.no_grad()
def fixed_rollout_metrics(policy, images, targets, aspects, *, steps_per_amplitude):
    policy.eval()
    mapping, log_aspect, trace = rollout_policy(
        policy, images, steps_per_amplitude=steps_per_amplitude
    )
    errors = torch.linalg.vector_norm(mapping - targets, dim=-1).cpu().numpy()
    aspect_errors = torch.abs(torch.exp(log_aspect - aspects) - 1).cpu().numpy()
    return {
        "scope": "eight frozen training compositions; square analysis640 units",
        "qualifies_scanner_accuracy": False,
        "free_running_mapping_analysis_px": {
            "median": float(np.median(errors)),
            "p95": float(np.quantile(errors, 0.95)),
            "maximum": float(errors.max()),
        },
        "aspect_relative_error_median": float(np.median(aspect_errors)),
        "action_budget_per_amplitude": steps_per_amplitude,
        "trace": trace,
        "per_capture": [
            {"median": float(np.median(row)), "p95": float(np.quantile(row, 0.95))}
            for row in errors
        ],
    }


def train(
    data,
    output,
    *,
    steps=2500,
    batch=16,
    seed=20357,
    device="cuda",
    resume=False,
    rollout_budget=512,
):
    if min(steps, batch, rollout_budget) < 1:
        raise ValueError("Training steps, batch and rollout budget must be positive")

    output = Path(output)
    report, (images, targets, aspects) = load_fixed_data(data, device)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    policy = EditValuePolicy(EditPolicyConfig(**report["configuration"])).to(device)
    target_policy = deepcopy(policy).eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0002, weight_decay=0.0001)
    identity = {
        "schema": "oneshotscan-edit-policy-training-control-v1",
        "fixed_data_report_sha256": file_hash(Path(data) / "report.json"),
        "fixed_data_sha256": report["arrays_sha256"],
        "sources": source_identity(),
        "configuration": policy.config.to_dict(),
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "initial_parameter_sha256": parameter_hash(policy),
        "objective": (
            "clipped relative squared-error edit rewards; "
            "gamma0.8 bootstrapped returns; immediate-action auxiliary"
        ),
        "device_type": str(device).split(":")[0],
        "rollout_budget": rollout_budget,
    }
    identity = json.loads(json.dumps(identity))
    initial = torch.tensor(
        frame_map(policy.config.grid_hw, policy.config.analysis_edge),
        dtype=images.dtype,
        device=device,
    )
    chains = {
        "ids": torch.randint(len(images), (batch,), device=device),
        "mapping": initial[None].expand(batch, -1, -1).clone(),
        "aspect": images.new_zeros(batch),
        "age": torch.zeros(batch, dtype=torch.long, device=device),
        "amplitude": images.new_full((batch,), 32),
    }
    start_step = 0

    if resume:
        if (output / "summary.json").exists():
            raise ValueError("A completed training control must not be resumed")

        checkpoint = torch.load(
            output / "last.pt", map_location=device, weights_only=True
        )

        if checkpoint["identity"] != identity:
            raise ValueError(
                "The verified resume identity differs from this invocation"
            )

        policy.load_state_dict(checkpoint["state_dict"], strict=True)
        target_policy.load_state_dict(checkpoint["target_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        chains = checkpoint["chains"]
        start_step = int(checkpoint["step"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())

        if checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng"]]
            )
    else:
        if output.exists():
            raise FileExistsError("A new training output is required")

        output.mkdir(parents=True)
        write_json(output / "identity.json", identity)

    started = time.perf_counter()
    final = {"step": start_step, "optimizer_steps_this_segment": 0}
    log_mode = "a" if resume else "x"

    with (output / "training.jsonl").open(log_mode) as stream:
        for step in range(start_step + 1, steps + 1):
            policy.train()
            final = training_update(
                policy, target_policy, optimizer, images, targets, aspects, chains
            )
            final.update(step=step, segment_wall_seconds=time.perf_counter() - started)

            if step % 100 == 0:
                target_policy.load_state_dict(policy.state_dict(), strict=True)
                stream.write(json.dumps(final, allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps(final), flush=True)

            if step % 200 == 0 or step == steps:
                save_checkpoint(
                    output / "last.pt",
                    policy,
                    target_policy,
                    optimizer,
                    identity,
                    chains,
                    step,
                )

    metrics = fixed_rollout_metrics(
        policy, images, targets, aspects, steps_per_amplitude=rollout_budget
    )
    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "qualifies_scanner_accuracy": False,
        "final_training_minibatch": final,
        "free_running_training_control": metrics,
        "checkpoint_sha256": file_hash(output / "last.pt"),
        "resources_current_segment": {
            "device": (
                torch.cuda.get_device_name()
                if str(device).startswith("cuda")
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "wall_seconds": time.perf_counter() - started,
        },
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--manifest", required=True)
    preparation.add_argument("--subset-manifest", required=True)
    preparation.add_argument("--output", required=True)
    preparation.add_argument("--seed", type=int, default=20357)
    training = commands.add_parser("train")
    training.add_argument("--data", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--steps", type=int, default=2500)
    training.add_argument("--batch", type=int, default=16)
    training.add_argument("--seed", type=int, default=20357)
    training.add_argument("--device", default="cuda")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--rollout-budget", type=int, default=512)
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")
    (prepare if command == "prepare" else train)(**arguments)


if __name__ == "__main__":
    main()
