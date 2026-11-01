"""Train-only masked photographic pretraining and matched geometry controls."""

import argparse
from collections import Counter
from dataclasses import asdict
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

from oneshotscan.data.counterfactual_rgb import CounterfactualPairs
from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest
from oneshotscan.geometry.appearance_training import (
    capacity_indices,
    error_summary,
    pair_loss,
    scheduled_indices,
    sha256,
    source_hashes,
    tensor_batch,
)
from oneshotscan.geometry.masked_page import (
    MaskedPageConfig,
    MaskedPageGeometry,
    MaskedPagePretrainer,
    geometry_checkpoint,
    transfer_photographic_encoder,
)


def fingerprint(state):
    digest = hashlib.sha256()

    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def training_entries(manifest):
    payload = load_rgb_manifest(manifest)
    training = [entry for entry in payload["samples"] if entry["split"] == "train"]
    validation = [
        entry for entry in payload["samples"] if entry["split"] == "validation"
    ]
    training_ids = [entry["id"] for entry in training]

    if len(set(training_ids)) != len(training_ids):
        raise ValueError("Training capture IDs must be unique")

    if set(training_ids) & {entry["id"] for entry in validation}:
        raise ValueError("Training capture IDs overlap the development split")

    if {entry["source_dataset"] for entry in training} != {"doc3d", "uvdoc-raw"}:
        raise ValueError("Only Doc3D and UVDoc training captures are permitted")

    if any("native_rgb_hw" not in entry for entry in training):
        raise ValueError("Training frames require recorded native RGB proportions")

    return training


def learning_rate(step, steps):
    warmup = min(500, max(1, steps // 20))

    if step <= warmup:
        return 2e-4 * step / warmup

    progress = (step - warmup) / max(1, steps - warmup)
    return 2e-5 + 0.5 * (2e-4 - 2e-5) * (1 + math.cos(math.pi * progress))


def save_atomic(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def prepare_model(config, *, phase, manifest_hash, encoder_checkpoint=None):
    model = (
        MaskedPagePretrainer(config)
        if phase == "pretrain"
        else MaskedPageGeometry(config)
    )
    initial_encoder = fingerprint(model.encoder.state_dict())
    transfer = None

    if encoder_checkpoint is not None:
        if phase != "geometry":
            raise ValueError("Only geometry training transfers a photographic encoder")

        transfer = transfer_photographic_encoder(model, encoder_checkpoint)

        if transfer.get("manifest_sha256") != manifest_hash:
            raise ValueError("Pretraining and fine-tuning training manifests differ")

    return model, {
        "before_transfer": initial_encoder,
        "after_transfer": fingerprint(model.encoder.state_dict()),
        "pretraining_identity": transfer,
    }


def train(
    manifest,
    output,
    *,
    phase,
    steps=50000,
    groups=2,
    seed=12017,
    input_edge=512,
    fixed_eight=False,
    encoder_checkpoint=None,
    resume=False,
    device="cuda",
):
    if phase not in ("pretrain", "geometry") or min(steps, groups) < 1:
        raise ValueError("Training needs a valid phase and positive work sizes")

    if phase == "pretrain" and encoder_checkpoint is not None:
        raise ValueError("Pretraining starts from random weights")

    output = Path(output)

    if output.exists() != resume:
        raise ValueError("Inspect existing output and request resume explicitly")

    entries = training_entries(manifest)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    config = MaskedPageConfig(input_edge=input_edge)
    manifest_hash = sha256(manifest)
    model, initialization = prepare_model(
        config,
        phase=phase,
        manifest_hash=manifest_hash,
        encoder_checkpoint=encoder_checkpoint,
    )
    selected = (
        capacity_indices(entries, seed) if fixed_eight else list(range(len(entries)))
    )
    identity = {
        "schema": "oneshotscan-masked-page-training-v1",
        "phase": phase,
        "configuration": asdict(config),
        "steps": steps,
        "groups": groups,
        "rgb_batch_size": groups * 2,
        "seed": seed,
        "fixed_eight": fixed_eight,
        "manifest_sha256": manifest_hash,
        "training_ids": [entries[index]["id"] for index in selected],
        "source_sha256": source_hashes(),
        "encoder_checkpoint_sha256": (
            sha256(encoder_checkpoint) if encoder_checkpoint is not None else None
        ),
        "encoder_initialization": initialization,
        "objective": (
            "masked normalized photographic patch MSE, mask ratio 0.75"
            if phase == "pretrain"
            else "mean + 0.25 tail10 + 0.25 perimeter source-frame L2; 10 log aspect"
        ),
        "input": "unmarked RGB; full photographic background retained",
        "external_weights": False,
        "native_accuracy_claim": False,
    }
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.05)
    start_step = 0
    seen = set()

    if resume:
        if (output / "summary.json").exists():
            raise ValueError("Completed training must not be resumed")

        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)

        if state["identity"] != identity or state["step"] >= steps:
            raise ValueError("Resume identity differs or all prescribed steps are done")

        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])

        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["rng_cuda"], device)

        start_step = state["step"]
        seen.update(state["seen_training_ids"])
    else:
        output.mkdir(parents=True)
        (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")

    pages = RGBPages(manifest, "train", seed=seed)
    assert [entry["id"] for entry in pages.entries] == [
        entry["id"] for entry in entries
    ]
    pairs = CounterfactualPairs(
        pages, edge=input_edge, seed=seed, grid_hw=config.grid_hw
    )
    frozen = (
        {index: pairs.pair(index, 0, intervene=False) for index in selected}
        if fixed_eight
        else {}
    )
    started = time.perf_counter()
    final = None
    history_path = output / "training.jsonl"
    history_mode = "a" if resume else "x"

    with history_path.open(history_mode) as history:
        for step in range(start_step + 1, steps + 1):
            indices = scheduled_indices(selected, step, groups, seed)
            records = [
                (
                    frozen[index]
                    if fixed_eight
                    else pairs.pair(index, step, intervene=False)
                )
                for index in indices
            ]
            pixels, targets, aspect_targets = tensor_batch(records, device)
            rate = learning_rate(step, steps)

            for group in optimizer.param_groups:
                group["lr"] = rate

            optimizer.zero_grad(set_to_none=True)

            if phase == "pretrain":
                generator = torch.Generator().manual_seed(seed * 1000003 + step)
                prediction, mask = model(pixels, generator=generator)
                loss = model.loss(pixels, prediction, mask)
                terms = {"masked_normalized_patch_mse": loss}
                errors = None
            else:
                chart, aspect = model(pixels)
                loss, terms, errors = pair_loss(
                    chart,
                    aspect,
                    targets,
                    aspect_targets,
                    edge=input_edge,
                    consistency=0,
                )

            if not torch.isfinite(loss):
                raise ValueError("Training loss is not finite")

            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            optimizer.step()
            seen.update(record["id"] for record in records)

            if step == 1 or step % 100 == 0 or step == steps:
                final = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "gradient_norm_before_clip": float(gradient_norm),
                    "learning_rate": rate,
                    "seen_training_captures": len(seen),
                    "segment_wall_seconds": time.perf_counter() - started,
                }

                if errors is not None:
                    final["training_analysis_pixel_error"] = error_summary(errors)

                line = json.dumps(final)
                history.write(line + "\n")
                history.flush()
                print(line, flush=True)

            if step % 250 == 0 or step == steps:
                state = {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": (
                        torch.cuda.get_rng_state(device)
                        if device.startswith("cuda")
                        else None
                    ),
                    "seen_training_ids": sorted(seen),
                }

                if phase == "geometry":
                    checkpoint = geometry_checkpoint(model, identity, **state)
                else:
                    checkpoint = {
                        "schema": "oneshotscan-masked-page-pretraining-v1",
                        "configuration": asdict(config),
                        "identity": identity,
                        "state_dict": model.state_dict(),
                        "encoder_state_dict": model.encoder.state_dict(),
                        **state,
                    }

                save_atomic(checkpoint, output / "last.pt")

    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "final_training_minibatch": final,
        "seen_training_ids": sorted(seen),
        "checkpoint_sha256": sha256(output / "last.pt"),
        "resources_final_segment": {
            "device": (
                torch.cuda.get_device_name(device)
                if device.startswith("cuda")
                else device
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device)
                if device.startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "wall_seconds": time.perf_counter() - started,
        },
        "qualifies_native_accuracy": False,
    }

    if fixed_eight and phase == "geometry":
        model.eval()
        all_errors = []

        with torch.no_grad():
            for record in frozen.values():
                pixels, targets, aspect_targets = tensor_batch([record], device)
                chart, aspect = model(pixels)
                _, _, errors = pair_loss(
                    chart,
                    aspect,
                    targets,
                    aspect_targets,
                    edge=input_edge,
                    consistency=0,
                )
                all_errors.append(errors.flatten())

        summary["fixed_eight_training_analysis_pixel_error"] = error_summary(
            torch.cat(all_errors)
        )

    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("pretrain", "geometry"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--groups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=12017)
    parser.add_argument("--input-edge", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fixed-eight", action="store_true")
    parser.add_argument("--encoder-checkpoint")
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
