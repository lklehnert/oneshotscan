"""Training-eight learnability of RGB-conditioned joint geometry potentials."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.joint_potentials import (
    JointPotentialConfig,
    JointPotentialModel,
    decode_joint,
    retained_candidates,
    training_objective,
)


def write_json(path, payload):
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = (
        "evaluation/joint_potential_control.py",
        "geometry/joint_potentials.py",
        "geometry/joint_discrete_map.py",
        "data/rgb_data.py",
    )
    return {name: file_hash(root / name) for name in names}


def parameter_hash(model):
    digest = hashlib.sha256()

    for name, value in model.named_parameters():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def load_fixed_data(data, device):
    data = Path(data)
    receipt = json.loads((data / "report.json").read_text())
    path = data / "fixed-compositions.npz"

    if file_hash(path) != receipt["arrays_sha256"]:
        raise ValueError("The frozen training data differ from their receipt")

    if len(receipt["selected_ids"]) != 8 or len(set(receipt["selected_ids"])) != 8:
        raise ValueError("The fixed control requires eight distinct training captures")

    with np.load(path, allow_pickle=False) as arrays:
        images, targets, aspects = (
            torch.from_numpy(arrays[name].copy()).to(device)
            for name in ("images", "targets", "log_aspect")
        )

    if not all(torch.isfinite(value).all() for value in (images, targets, aspects)):
        raise ValueError("The fixed training tensors must be finite")

    configuration = receipt["configuration"]
    expected_nodes = int(np.prod(configuration["grid_hw"]))
    expected_edge = configuration["image_edge"]

    if images.shape != (8, 3, expected_edge, expected_edge):
        raise ValueError("Frozen RGB dimensions differ from their configuration")

    if targets.shape != (8, expected_nodes, 2) or aspects.shape != (8,):
        raise ValueError("Frozen geometry dimensions differ from their configuration")

    targets = targets / (configuration["analysis_edge"] - 1)
    return receipt, images, targets, aspects


def error_summary(errors):
    errors = np.asarray(errors)
    return {
        "median": float(np.median(errors)),
        "p95": float(np.quantile(errors, 0.95)),
        "maximum": float(errors.max()),
    }


@torch.no_grad()
def control_metrics(model, images, targets, aspects, *, joint_iterations=30):
    model.eval()
    configuration = model.config
    prediction = model(images)
    candidates, _, _, predicted_aspects = retained_candidates(prediction, configuration)
    scale = configuration.analysis_edge - 1
    unary_error = torch.linalg.vector_norm(candidates[:, :, 0] - targets, dim=-1)
    oracle_error = torch.linalg.vector_norm(candidates - targets[:, :, None], dim=-1)
    oracle_error = oracle_error.min(dim=-1).values
    joint_maps, _, diagnostics = decode_joint(
        prediction, configuration, iterations=joint_iterations
    )
    truth = targets.cpu().numpy()
    joint_error = np.linalg.norm(joint_maps - truth, axis=-1)
    relative_aspect = (predicted_aspects - aspects).exp().sub(1).abs().cpu().numpy()
    return {
        "scope": "eight frozen training captures; analysis640 pixels",
        "qualifies_scanner_accuracy": False,
        "independent_hard_mode_analysis_px": error_summary(
            unary_error.cpu().numpy() * scale
        ),
        "joint_hard_mode_analysis_px": error_summary(joint_error * scale),
        "annotation_nearest_retained_candidate_analysis_px": error_summary(
            oracle_error.cpu().numpy() * scale
        ),
        "aspect_relative_error": error_summary(relative_aspect),
        "joint_solver": diagnostics,
        "bound_scope": "supplied potentials on retained candidates only",
        "annotation_role": "training targets and scores; nearest-candidate arm is an annotation-assisted diagnostic",
    }


def save_checkpoint(path, model, optimizer, identity, step):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": "oneshotscan-joint-potentials-checkpoint-v1",
            "identity": identity,
            "configuration": model.config.to_dict(),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
            ),
        },
        temporary,
    )
    os.replace(temporary, path)


def train(data, output, *, steps=2500, seed=20413, device="cuda", joint_iterations=30):
    if min(steps, joint_iterations) < 1:
        raise ValueError("Training and inference iteration budgets must be positive")

    output = Path(output)

    if output.exists():
        raise FileExistsError("Inspect existing trial state before any retry")

    receipt, images, targets, aspects = load_fixed_data(data, device)
    previous_configuration = receipt["configuration"]
    configuration = JointPotentialConfig(
        grid_hw=tuple(previous_configuration["grid_hw"]),
        image_edge=previous_configuration["image_edge"],
        analysis_edge=previous_configuration["analysis_edge"],
    )
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = JointPotentialModel(configuration).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    identity = {
        "schema": "oneshotscan-joint-potential-capacity-control-v1",
        "configuration": configuration.to_dict(),
        "sources": source_identity(),
        "fixed_report_sha256": file_hash(Path(data) / "report.json"),
        "fixed_arrays_sha256": receipt["arrays_sha256"],
        "initial_parameter_sha256": parameter_hash(model),
        "steps": steps,
        "seed": seed,
        "batch": len(images),
        "device_type": str(device).split(":")[0],
        "objective": "categorical source-cell NLL plus subcell and neighbor-displacement Huber losses and log aspect",
        "pretrained_weights": False,
        "candidate_count": configuration.candidates,
        "joint_iterations": joint_iterations,
    }
    output.mkdir(parents=True)
    write_json(output / "identity.json", identity)
    started = time.perf_counter()
    final = {}

    with (output / "training.jsonl").open("x") as stream:
        for step in range(1, steps + 1):
            model.train()
            progress = step / steps
            learning_rate = 0.00003 + 0.00027 * (1 + math.cos(math.pi * progress)) / 2

            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            prediction = model(images)
            loss, terms = training_objective(
                prediction, targets, aspects, configuration
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 100, error_if_nonfinite=True
            )
            optimizer.step()

            if step % 100 == 0 or step == steps:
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
                    "pre_update_independent_training_analysis_px": error_summary(
                        errors
                    ),
                    "gradient_norm_before_clip": float(gradient_norm),
                    "learning_rate": learning_rate,
                    "wall_seconds": time.perf_counter() - started,
                }
                stream.write(json.dumps(final, allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps(final), flush=True)

            if step % 200 == 0 or step == steps:
                save_checkpoint(output / "last.pt", model, optimizer, identity, step)

    metrics = control_metrics(
        model, images, targets, aspects, joint_iterations=joint_iterations
    )
    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "qualifies_scanner_accuracy": False,
        "selected_training_ids": receipt["selected_ids"],
        "final_training_minibatch": final,
        "free_running_training_control": metrics,
        "checkpoint_sha256": file_hash(output / "last.pt"),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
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
            "wall_seconds": time.perf_counter() - started,
        },
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=20413)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--joint-iterations", type=int, default=30)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
