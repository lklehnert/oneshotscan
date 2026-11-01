"""Full-corpus training of hard source-cell and neighbor potentials."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import resource
import time
import uuid

import numpy as np
import torch

from oneshotscan.data.joint_potential_data import load_cache
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.joint_potential_control import error_summary, parameter_hash
from oneshotscan.geometry.joint_potentials import (
    JointPotentialConfig,
    JointPotentialModel,
    retained_candidates,
    training_objective,
)


SCHEMA = "oneshotscan-joint-potential-full-training-v1"
CHECKPOINT_SCHEMA = "oneshotscan-joint-potential-full-checkpoint-v1"


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = (
        "evaluation/joint_potential_training.py",
        "evaluation/joint_potential_control.py",
        "data/joint_potential_data.py",
        "geometry/joint_potentials.py",
        "geometry/joint_discrete_map.py",
    )
    return {name: file_hash(root / name) for name in names}


def balanced_rows(records, batch, rng):
    if type(batch) is not int or batch < 2 or batch % 2:
        raise ValueError("A balanced batch requires an even positive capture count")

    selected = []

    for source in ("doc3d", "uvdoc-raw"):
        indices = [
            i for i, record in enumerate(records) if record["source_dataset"] == source
        ]

        if not indices:
            raise ValueError("Both permitted training sources need cached compositions")

        selected.extend(rng.choice(indices, batch // 2, replace=True).tolist())

    return rng.permutation(selected)


def batch_tensors(arrays, rows, device):
    images = torch.from_numpy(np.asarray(arrays["images"][rows]).copy()).to(device)
    targets = torch.from_numpy(np.asarray(arrays["targets"][rows]).copy()).to(device)
    aspects = torch.from_numpy(np.asarray(arrays["log_aspect"][rows]).copy()).to(device)
    return images.float().div_(255), targets, aspects


def save_checkpoint(path, model, optimizer, identity, step, rng, seen, initial_hash):
    temporary = path.with_suffix(".tmp")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "identity": identity,
        "configuration": model.config.to_dict(),
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy_rng_json": json.dumps(rng.bit_generator.state),
        "seen_training_ids": sorted(seen),
        "initial_parameter_sha256": initial_hash,
    }
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model(checkpoint, *, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Unknown joint-potential checkpoint schema")

    configuration = JointPotentialConfig(**payload["configuration"])
    configuration.validate()
    model = JointPotentialModel(configuration)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload


def restore_training(path, model, optimizer, identity, rng):
    payload = torch.load(path, map_location="cpu", weights_only=True)

    if (
        payload.get("schema") != CHECKPOINT_SCHEMA
        or canonical(payload["identity"]) != identity
    ):
        raise ValueError(
            "The checkpoint does not match the requested training identity"
        )

    if not 0 <= payload["step"] < identity["steps"]:
        raise ValueError("Completed or invalid training checkpoints cannot resume")

    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng"])
    rng.bit_generator.state = json.loads(payload["numpy_rng_json"])

    if identity["device_type"] == "cuda":
        if len(payload["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from the saved RNG state")

        torch.cuda.set_rng_state_all(payload["cuda_rng"])

    return payload


def train(
    cache,
    output,
    *,
    steps=50000,
    batch=4,
    seed=21317,
    device="cuda",
    channels=32,
    hidden=256,
    resume=False,
    max_steps=None,
    checkpoint_every=500,
):
    if steps < 1 or checkpoint_every < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("Training and segment budgets must be positive")

    output = Path(output)

    if output.exists() and (not resume or (output / "summary.json").exists()):
        raise FileExistsError(
            "Inspect existing trial state before a strict incomplete resume"
        )

    if resume and not output.exists():
        raise FileNotFoundError("The requested incomplete trial is absent")

    receipt, arrays = load_cache(cache)
    configuration = replace(
        JointPotentialConfig(**receipt["identity"]["configuration"]),
        channels=channels,
        hidden=hidden,
    )
    configuration.validate()
    rng = np.random.default_rng(seed)
    balanced_rows(receipt["records"], batch, np.random.default_rng(seed))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = JointPotentialModel(configuration).to(device)
    initial_hash = parameter_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    identity = canonical(
        {
            "schema": SCHEMA,
            "configuration": configuration.to_dict(),
            "cache_report_sha256": file_hash(Path(cache) / "report.json"),
            "manifest_sha256": receipt["identity"]["manifest_sha256"],
            "steps": steps,
            "batch": batch,
            "seed": seed,
            "device_type": str(device).split(":")[0],
            "sources": source_identity(),
            "objective": "categorical NLL + 0.1 subcell Huber + 0.1 neighbor Huber + log aspect L1",
            "optimizer": "AdamW, weight decay 0.0001, cosine LR 0.0003 to 0.00003",
            "training_sampling": "equal Doc3D/UVDoc draws from frozen compositions with replacement",
            "pretrained_weights": False,
            "development_selection": False,
        }
    )
    seen = set()
    start_step = 0

    if resume:
        saved_identity = json.loads((output / "identity.json").read_text())

        if saved_identity != identity:
            raise ValueError("The incomplete trial identity differs from this request")

        saved = restore_training(output / "last.pt", model, optimizer, identity, rng)
        start_step = saved["step"]
        initial_hash = saved["initial_parameter_sha256"]
        seen = set(saved["seen_training_ids"])
    else:
        output.mkdir(parents=True)
        write_json(output / "identity.json", identity)
        save_checkpoint(
            output / "last.pt", model, optimizer, identity, 0, rng, seen, initial_hash
        )

    stop_step = steps if max_steps is None else min(steps, start_step + max_steps)
    segment = f"segment-{start_step:06d}-{uuid.uuid4().hex[:12]}"
    started = time.perf_counter()
    final = {}
    model.train()

    with (output / f"{segment}.jsonl").open("x") as journal:
        for step in range(start_step + 1, stop_step + 1):
            learning_rate = (
                0.00003 + 0.00027 * (1 + math.cos(math.pi * step / steps)) / 2
            )

            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            rows = balanced_rows(receipt["records"], batch, rng)
            seen.update(receipt["records"][int(row)]["id"] for row in rows)
            images, targets, aspects = batch_tensors(arrays, rows, device)
            prediction = model(images)
            loss, terms = training_objective(
                prediction, targets, aspects, configuration
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 100, error_if_nonfinite=True
            )
            optimizer.step()

            if step % 100 == 0 or step == stop_step:
                with torch.no_grad():
                    candidates, _, _, _ = retained_candidates(prediction, configuration)
                    errors = torch.linalg.vector_norm(
                        candidates[:, :, 0] - targets, dim=-1
                    )
                    errors = errors.cpu().numpy() * (configuration.analysis_edge - 1)

                final = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "pre_update_training_unary_analysis_px": error_summary(errors),
                    "gradient_norm_before_clip": float(gradient),
                    "learning_rate": learning_rate,
                    "seen_training_ids": len(seen),
                    "compositions_presented": step * batch,
                    "segment_wall_seconds": time.perf_counter() - started,
                }
                journal.write(json.dumps(final, allow_nan=False) + "\n")
                journal.flush()
                print(json.dumps(final), flush=True)

            if step % checkpoint_every == 0 or step == stop_step:
                save_checkpoint(
                    output / "last.pt",
                    model,
                    optimizer,
                    identity,
                    step,
                    rng,
                    seen,
                    initial_hash,
                )

    summary = {
        "identity": identity,
        "complete": stop_step == steps,
        "completed_steps": stop_step,
        "segment_start_step": start_step,
        "final_training_minibatch": final,
        "initial_parameter_sha256": initial_hash,
        "seen_training_ids": sorted(seen),
        "seen_training_ids_by_source": {
            source: len(
                {
                    record["id"]
                    for record in receipt["records"]
                    if record["source_dataset"] == source and record["id"] in seen
                }
            )
            for source in ("doc3d", "uvdoc-raw")
        },
        "training_validation_capture_overlap": receipt[
            "training_validation_capture_overlap"
        ],
        "checkpoint_sha256": file_hash(output / "last.pt"),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "qualifies_scanner_accuracy": False,
        "resources": {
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
            "segment_wall_seconds": time.perf_counter() - started,
        },
    }
    write_json(
        output / ("summary.json" if summary["complete"] else f"{segment}-summary.json"),
        summary,
    )
    print("SUMMARY", output, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=21317)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
