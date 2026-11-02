"""Paired training-eight test of learning through disposable RGB-only updates."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.data.training_policy import require_training_backgrounds
from oneshotscan.evaluation.cyclic_training_control import (
    load_fixed_geometry,
    summarize_errors,
)
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.cyclic_equivariance import (
    CyclicConfig,
    CyclicPageMap,
    cyclic_objective,
    rotate_mapping,
)
from oneshotscan.geometry.cyclic_preprocessing import NORMALIZATION, prepare_images
from oneshotscan.geometry.meta_adaptation import (
    AdaptationConfig,
    adapt_parameters,
    consistency_loss,
    functional_prediction,
    homography_view,
    probe_homography,
    save_adaptation_model,
)


SELF_SUPERVISION_WEIGHT = 0.1


def state_hash(model):
    digest = hashlib.sha256()

    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def prepare_data(data, manifest, learner):
    images, ids, xy, xyz, identity = load_fixed_geometry(data, manifest)
    images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float()
    images = prepare_images(images, learner.input_edge)
    queries = unit_lattice((learner.grid_edge, learner.grid_edge))
    targets, aspects, fine = [], [], []

    for source_xy, source_xyz in zip(xy, xyz):
        target, aspect = canonical_target(source_xy, source_xyz)
        target = (target + 0.5) / 640
        fine.append(target)
        targets.append(sample_grid(target, queries))
        aspects.append(math.log(aspect))

    prepared = (
        images,
        torch.from_numpy(np.stack(targets)).float(),
        torch.tensor(aspects, dtype=torch.float32),
    )
    return prepared, ids, fine, identity


def task_objective(model, image, target, aspect, matrix, config, regime):
    if regime == "meta":
        adapted = adapt_parameters(model, image, matrix, config, differentiable=True)
        original = functional_prediction(
            model, adapted.parameters, adapted.buffers, image
        )
        transformed = functional_prediction(
            model, adapted.parameters, adapted.buffers, adapted.probe
        )
    elif regime == "joint":
        original = model(image)
        transformed = model(homography_view(image, matrix))
    else:
        raise ValueError("Unknown adaptation training regime")

    supervised, _ = cyclic_objective(
        original, target, aspect, coordinate_scale=config.coordinate_scale
    )
    self_supervised, _ = consistency_loss(original, transformed, matrix, config)
    loss = supervised + SELF_SUPERVISION_WEIGHT * self_supervised
    diagnostics = {
        "supervised_analysis640_px": float(supervised.detach().cpu()),
        "self_supervised_loss": float(self_supervised.detach().cpu()),
    }
    return loss, diagnostics


def score_predictions(predictions, prepared, fine, ids):
    query_errors, dense_errors, captures = [], [], []
    queries = unit_lattice((177, 121))

    for index, (mapping, aspect) in enumerate(predictions):
        target = prepared[1][index].numpy()
        alternatives = [np.rot90(mapping, turns) for turns in range(4)]
        penalty = math.sqrt(2) * 640
        alignment_losses = []

        for value in alternatives:
            error = np.linalg.norm((value - target) * 640, axis=-1)
            alignment_losses.append(np.where(np.isfinite(error), error, penalty).mean())

        turns = int(np.argmin(alignment_losses))
        aligned = alternatives[turns]
        query_error = np.linalg.norm((aligned - target) * 640, axis=-1)
        finite_sites = np.isfinite(aligned).all(axis=-1)
        finite_grid = np.where(finite_sites[..., None], aligned, 0)
        dense_prediction = sample_grid(finite_grid, queries)
        dense_support = sample_grid(finite_sites[..., None].astype(float), queries)
        dense_error = np.linalg.norm(
            (dense_prediction - sample_grid(fine[index], queries)) * 640, axis=-1
        )
        query_error = np.where(np.isfinite(query_error), query_error, penalty)
        dense_valid = (dense_support[..., 0] >= 1 - 1e-7) & np.isfinite(dense_error)
        dense_error = np.where(dense_valid, dense_error, penalty)
        query_errors.extend(query_error.ravel())
        dense_errors.extend(dense_error.ravel())
        captures.append(
            {
                "id": str(ids[index]),
                "post_prediction_annotation_gauge_turns": turns,
                "query_analysis640_px": summarize_errors(query_error),
                "dense_analysis640_px": summarize_errors(dense_error),
                "absolute_log_aspect": abs(
                    aspect * (-1) ** turns - float(prepared[2][index])
                ),
            }
        )

    return {
        "query_analysis640_px": summarize_errors(query_errors),
        "dense_analysis640_px": summarize_errors(dense_errors),
        "captures": captures,
        "qualifies_scanner_accuracy": False,
        "support_policy": "all raw training sites; not native resampling qualification",
    }


def score_model(model, prepared, fine, ids, config, device):
    previous_mode = model.training
    model.eval()
    before, after, diagnostics = [], [], []
    matrix = probe_homography(config.probe_seed)

    try:
        for index in range(len(ids)):
            image = prepared[0][index : index + 1].to(device)

            with torch.enable_grad():
                adapted = adapt_parameters(model, image, matrix, config)

            with torch.no_grad():
                prediction = functional_prediction(
                    model, adapted.parameters, adapted.buffers, image
                )
                transformed_before = model(adapted.probe)
                transformed_after = functional_prediction(
                    model, adapted.parameters, adapted.buffers, adapted.probe
                )
                loss_before, _ = consistency_loss(
                    adapted.before_prediction, transformed_before, matrix, config
                )
                loss_after, _ = consistency_loss(
                    prediction, transformed_after, matrix, config
                )

            before.append(
                (
                    adapted.before_prediction[0][0].cpu().numpy(),
                    float(adapted.before_prediction[1][0].cpu()),
                )
            )
            after.append(
                (prediction[0][0].cpu().numpy(), float(prediction[1][0].cpu()))
            )
            diagnostics.append(
                {
                    "id": str(ids[index]),
                    "self_supervised_loss_before": float(loss_before.cpu()),
                    "self_supervised_loss_after": float(loss_after.cpu()),
                    "fast_parameter_delta_norm": float(
                        adapted.diagnostics["fast_parameter_delta_norm"].cpu()
                    ),
                }
            )
    finally:
        model.train(previous_mode)

    return {
        "before": score_predictions(before, prepared, fine, ids),
        "after": score_predictions(after, prepared, fine, ids),
        "adaptation": diagnostics,
        "inference_geometry_annotation_access": False,
        "cross_image_parameter_carryover": False,
    }


def training_draw(step, sources, seed):
    rng = np.random.default_rng(seed + 104729 * step)
    sources = np.asarray(sources)
    indices = np.concatenate(
        [
            rng.choice(np.flatnonzero(sources == source), 2, replace=False)
            for source in ("doc3d", "uvdoc-raw")
        ]
    )
    turns = int(rng.integers(0, 4))
    probe_seeds = rng.integers(0, 2**63 - 1, size=len(indices), dtype=np.int64)
    return indices, turns, probe_seeds


def train(
    data,
    manifest,
    output,
    *,
    steps=2500,
    device="cuda",
    regime="meta",
    input_edge=257,
    grid_edge=33,
    seed=49123,
):
    learner = CyclicConfig(
        input_edge=input_edge, grid_edge=grid_edge, mode="conventional-control"
    )
    config = AdaptationConfig()
    output = Path(output)

    if (
        type(steps) is not int
        or not 1 <= steps <= 100000
        or type(seed) is not int
        or not 0 <= seed < 2**31
        or regime not in ("meta", "joint")
    ):
        raise ValueError("Unsupported training-eight adaptation experiment")

    if output.exists() or output.is_symlink():
        raise FileExistsError("Adaptation training requires a fresh output directory")

    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Requested adaptation device is unavailable")

    if device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (
        ":4096:8",
        ":16:8",
    ):
        raise ValueError("Deterministic CUDA requires a reviewed workspace setting")

    prepared, ids, fine, identity = prepare_data(data, manifest, learner)
    background_policy = require_training_backgrounds(
        manifest, [str(identifier) for identifier in ids]
    )
    sources = [sample["source_dataset"] for sample in identity["samples"]]
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CyclicPageMap(learner).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=1e-5
    )
    initial_state = state_hash(model)
    initial = score_model(model, prepared, fine, ids, config, device)
    output.mkdir()
    write_json(
        output / "identity.json",
        {
            "learner": asdict(learner),
            "adaptation": asdict(config),
            "regime": regime,
            "seed": seed,
            "steps": steps,
            "data": identity,
            "training_background_policy": background_policy,
            "normalization": NORMALIZATION,
            "initial_state_sha256": initial_state,
        },
    )
    draw_hash = hashlib.sha256()
    started = time.monotonic()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with (output / "training.jsonl").open("x") as trace:
        for step in range(1, steps + 1):
            indices, turns, probe_seeds = training_draw(step, sources, seed)
            draw_hash.update(indices.astype("<i8").tobytes())
            draw_hash.update(bytes([turns]))
            draw_hash.update(probe_seeds.astype("<i8").tobytes())
            optimizer.zero_grad(set_to_none=True)
            task_records = []

            for index, probe_seed in zip(indices, probe_seeds):
                image = torch.rot90(
                    prepared[0][index : index + 1].to(device), turns, dims=(-2, -1)
                )
                target = rotate_mapping(
                    prepared[1][index : index + 1].to(device), turns
                )
                aspect = (-1) ** turns * prepared[2][index : index + 1].to(device)
                matrix = probe_homography(int(probe_seed))
                loss, record = task_objective(
                    model, image, target, aspect, matrix, config, regime
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "The adaptation outer objective became nonfinite"
                    )

                (loss / len(indices)).backward()
                task_records.append(record)

            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)

            if not torch.isfinite(gradient_norm):
                raise RuntimeError("The adaptation outer gradient became nonfinite")

            optimizer.step()
            schedule.step()

            if step == 1 or step % 250 == 0 or step == steps:
                score = score_model(model, prepared, fine, ids, config, device)
                record = {
                    "step": step,
                    "outer_gradient_norm_before_clip": float(gradient_norm.cpu()),
                    "tasks": task_records,
                    "score": score,
                }
                trace.write(json.dumps(record) + "\n")
                trace.flush()
                temporary = output / "recovery.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "regime": regime,
                        "learner": asdict(learner),
                        "adaptation": asdict(config),
                        "data": identity,
                        "seed": seed,
                        "steps": steps,
                        "draw_schedule_sha256": draw_hash.hexdigest(),
                        "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(),
                        "torch_rng": torch.random.get_rng_state(),
                        "cuda_rng": (
                            torch.cuda.get_rng_state_all() if device == "cuda" else []
                        ),
                    },
                    temporary,
                )
                os.replace(temporary, output / "recovery.pt")
                print(
                    json.dumps(
                        {
                            "step": step,
                            "before": score["before"]["dense_analysis640_px"],
                            "after": score["after"]["dense_analysis640_px"],
                        }
                    ),
                    flush=True,
                )

    if device == "cuda":
        torch.cuda.synchronize()

    wall = time.monotonic() - started
    final = score_model(model, prepared, fine, ids, config, device)
    save_adaptation_model(output / "model.pt", model, config, regime)
    summary = {
        "schema": "oneshotscan-meta-adaptation-training-eight-v1",
        "complete": True,
        "qualifies_scanner_accuracy": False,
        "regime": regime,
        "learner": asdict(learner),
        "adaptation": asdict(config),
        "self_supervision_weight": SELF_SUPERVISION_WEIGHT,
        "normalization": NORMALIZATION,
        "data": identity,
        "training_background_policy": background_policy,
        "prepared_rgb_sha256": hashlib.sha256(
            prepared[0].numpy().tobytes()
        ).hexdigest(),
        "initial_state_sha256": initial_state,
        "draw_schedule_sha256": draw_hash.hexdigest(),
        "steps": steps,
        "batch_size": 4,
        "seed": seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "initial": initial,
        "final": final,
        "wall_seconds": wall,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else 0
        ),
        "peak_process_rss_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "model_sha256": file_hash(output / "model.pt"),
        "final_state_sha256": state_hash(model),
        "source_sha256": {
            "training": file_hash(Path(__file__)),
            "adaptation": file_hash(
                Path(__file__).parents[1] / "geometry/meta_adaptation.py"
            ),
            "learner": file_hash(
                Path(__file__).parents[1] / "geometry/cyclic_equivariance.py"
            ),
        },
        "usefulness_gate": {
            "frame": "training-eight dense analysis640 pixels; not native qualification",
            "requirements": [
                "meta after median below 1 and p95 below 3",
                "meta after median and p95 lower than meta before",
                "meta after median and p95 lower than joint after",
            ],
            "cross_image_parameter_carryover": False,
        },
    }
    write_json(output / "summary.json", summary)
    return summary


def compare_training_controls(meta, joint):
    if meta.get("regime") != "meta" or joint.get("regime") != "joint":
        raise ValueError("The comparison requires one meta and one joint result")

    paired_fields = (
        "learner",
        "adaptation",
        "self_supervision_weight",
        "normalization",
        "data",
        "training_background_policy",
        "prepared_rgb_sha256",
        "initial_state_sha256",
        "draw_schedule_sha256",
        "steps",
        "batch_size",
        "seed",
        "parameters",
        "source_sha256",
    )

    if (
        not meta.get("complete")
        or not joint.get("complete")
        or any(meta.get(field) != joint.get(field) for field in paired_fields)
        or any(field not in meta or field not in joint for field in paired_fields)
    ):
        raise ValueError("The adaptation controls are incomplete or not paired")

    before = meta["final"]["before"]["dense_analysis640_px"]
    after = meta["final"]["after"]["dense_analysis640_px"]
    control_after = joint["final"]["after"]["dense_analysis640_px"]
    passed = (
        after["median"] < 1
        and after["p95"] < 3
        and all(after[key] < before[key] for key in ("median", "p95"))
        and all(after[key] < control_after[key] for key in ("median", "p95"))
    )
    return {
        "schema": "oneshotscan-meta-adaptation-capacity-comparison-v1",
        "qualifies_scanner_accuracy": False,
        "usefulness_gate_passed": bool(passed),
        "frame": "training-eight dense analysis640 pixels",
        "meta_before": before,
        "meta_after": after,
        "joint_before": joint["final"]["before"]["dense_analysis640_px"],
        "joint_after": control_after,
        "paired_fields": list(paired_fields),
        "interpretation": "training capacity and update usefulness only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--regime", choices=("meta", "joint"), required=True)
    parser.add_argument("--input-edge", type=int, default=257)
    parser.add_argument("--grid-edge", type=int, default=33)
    parser.add_argument("--seed", type=int, default=49123)
    arguments = parser.parse_args()
    train(**vars(arguments))


if __name__ == "__main__":
    main()
