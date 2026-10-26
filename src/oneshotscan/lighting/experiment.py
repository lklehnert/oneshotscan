"""Deterministic, recoverable training for the photo-only lighting stages."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.data.training_state import restore_progress, save_progress
from oneshotscan.lighting.paired_data import LightingBatchOrder


def configure_runtime(seed, device):
    if device not in {"cpu", "cuda"}:
        raise ValueError("Lighting training supports cpu or cuda")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA lighting training requested but unavailable")

        torch.cuda.set_per_process_memory_fraction(0.6)
        torch.cuda.reset_peak_memory_stats()


def device_batch(dataset, indices, device):
    batch = default_collate([dataset[index] for index in indices])
    return {
        name: value.to(device) if isinstance(value, torch.Tensor) else value
        for name, value in batch.items()
    }


def source_snapshot(output):
    root = Path(__file__).resolve().parents[1]
    receipts = {}

    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        receipts[str(relative)] = file_hash(path)

    return receipts


def save_selected(output, model, metadata, step, metrics):
    checkpoint = {
        "schema": model.SCHEMA,
        "config": asdict(model.config),
        "metadata": {
            **metadata,
            "best_step": step,
            "validation": {
                name: value for name, value in metrics.items() if name != "records"
            },
        },
        "state_dict": model.state_dict(),
    }
    temporary = output / "best.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output / "best.pt")


def validate_experiment(model, dataset, evaluate, output, step):
    previous = model.training
    model.eval()

    try:
        with torch.inference_mode():
            metrics = evaluate(model, dataset)
    finally:
        model.train(previous)

    score = float(metrics["selection_score"])

    if not np.isfinite(score):
        raise ValueError("Lighting validation returned a non-finite selection score")

    write_json(output / f"validation-{step}.json", metrics)
    print(
        json.dumps(
            {
                "step": step,
                **{key: value for key, value in metrics.items() if key != "records"},
            }
        ),
        flush=True,
    )
    return score, metrics


def train_experiment(
    factory,
    train,
    validation,
    output,
    *,
    metadata,
    loss_function,
    evaluate,
    steps,
    batch_size=4,
    seed=181,
    device="cuda",
    learning_rate=1e-3,
    checkpoint_every=100,
    validate_every=1000,
    resume=False,
):
    output = Path(output)

    if (
        min(steps, batch_size, checkpoint_every, validate_every) < 1
        or learning_rate <= 0
    ):
        raise ValueError(
            "Lighting training requires positive budgets and learning rate"
        )

    if not resume and (output.exists() or output.is_symlink()):
        raise FileExistsError("Lighting training needs a fresh output directory")

    if resume and not (output / "latest.pt").is_file():
        raise FileNotFoundError("Lighting training has no recovery checkpoint")

    configure_runtime(seed, device)
    model = factory().to(device)
    order = LightingBatchOrder(train.entries, batch_size, seed)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=min(3e-5, learning_rate)
    )
    metadata = {
        **metadata,
        "torch_version": str(torch.__version__),
        "config": asdict(model.config),
        "training_seed": seed,
        "augmentation_seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "device": device,
        "checkpoint_every": checkpoint_every,
        "validate_every": validate_every,
        "validation_pairs": len(validation.all_entries),
        "accepted_validation_pairs": len(validation),
        "rejected_validation_pairs": len(validation.rejected),
    }
    source_root = Path(__file__).resolve().parents[1]
    metadata["source_sha256"] = {
        str(path.relative_to(source_root)): file_hash(path)
        for path in sorted(source_root.rglob("*.py"))
    }
    identity = {"model_schema": model.SCHEMA, "metadata": metadata}

    if not resume:
        output.mkdir(parents=True)
        source_snapshot(output)
        write_json(output / "configuration.json", identity)

    summary = {
        "best_step": None,
        "best_score": None,
        "best_validation": None,
        "samples_seen": 0,
    }
    first_step = 1

    if resume:
        saved_step, summary = restore_progress(
            output / "latest.pt",
            metadata=identity,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=train.rng,
        )
        first_step = saved_step + 1

        if first_step > steps:
            raise ValueError(
                "Lighting experiment already completed; inspect its run report"
            )

    started = time.perf_counter()
    model.train()

    def checkpoint(step):
        save_progress(
            output / "latest.pt",
            metadata=identity,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=train.rng,
            step=step,
            summary=summary,
        )

    for step in range(first_step, steps + 1):
        batch = device_batch(train, order.next_indices(), device)
        losses = loss_function(model, batch)
        loss = losses["loss"]

        if not torch.isfinite(loss):
            raise ValueError("Lighting training produced a non-finite loss")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        summary["samples_seen"] += len(batch["id"])

        if step == 1 or step % checkpoint_every == 0:
            record = {
                "step": step,
                **{name: float(value.detach()) for name, value in losses.items()},
            }

            with (output / "training.jsonl").open("a") as destination:
                destination.write(json.dumps(record) + "\n")

            checkpoint(step)

        if step % validate_every == 0 or step == steps:
            score, metrics = validate_experiment(
                model, validation, evaluate, output, step
            )

            if summary["best_score"] is None or score < summary["best_score"]:
                save_selected(output, model, metadata, step, metrics)
                summary.update(
                    best_step=step, best_score=score, best_validation=metrics
                )

            checkpoint(step)

    summary.update(
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        trainable_parameters=sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        duration_seconds_this_invocation=time.perf_counter() - started,
        cuda_peak_allocated_bytes=(
            torch.cuda.max_memory_allocated() if device == "cuda" else 0
        ),
    )
    write_json(output / "run.json", summary)
    return summary
