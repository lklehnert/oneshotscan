"""Train photo-only aspect prediction on permitted page surfaces and subpages."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oneshotscan.aspect.data import ImageAspectPages
from oneshotscan.aspect.image import (
    ImageAspectConfig,
    ImageAspectNet,
    SCHEMA,
    save_image_aspect_checkpoint,
)
from oneshotscan.data.foreground import collate_foregrounds
from oneshotscan.data.io import write_json
from oneshotscan.data.training_state import BatchOrder, restore_progress, save_progress


REJECTION_ERROR = 24.0


def summarize_aspect(records):
    def summarize(items):
        errors = [record["relative_error"] for record in items]
        return {
            "samples": len(items),
            "rejected": sum(record["rejected"] for record in items),
            "median_relative_error": float(np.median(errors)),
            "p95_relative_error": float(np.quantile(errors, 0.95)),
            "mean_relative_error": float(np.mean(errors)),
            "observed_bbox_p95_relative_error": float(
                np.quantile(
                    [record["observed_bbox_relative_error"] for record in items], 0.95
                )
            ),
        }

    return {
        "all": summarize(records),
        "full_pages": summarize(
            [record for record in records if record["variant"] == 0]
        ),
        "material_subpages": summarize(
            [record for record in records if record["variant"] != 0]
        ),
        "boundary_source": "predicted from ordinary RGB; annotations used only for scoring",
        "capture_inputs": ["unmarked RGB photograph"],
        "rejected_relative_error": REJECTION_ERROR,
        "records": records,
    }


def evaluate_image_aspect(model, dataset):
    records = []
    model.eval()
    device = next(model.parameters()).device

    for batch, rejected in DataLoader(
        dataset, batch_size=8, num_workers=0, collate_fn=collate_foregrounds
    ):
        records.extend(
            {
                **record,
                "relative_error": REJECTION_ERROR,
                "observed_bbox_relative_error": REJECTION_ERROR,
            }
            for record in rejected
        )

        if batch is None:
            continue

        with torch.inference_mode():
            prediction = model(
                batch["image"].to(device),
                batch["mask"].to(device),
                batch["boundary_features"].to(device),
            ).cpu()

        errors = (torch.exp(prediction - batch["log_ratio"]) - 1).abs()
        observed = (
            torch.exp(batch["boundary_features"][:, -1] - batch["log_ratio"]) - 1
        ).abs()

        for number, identifier in enumerate(batch["id"]):
            records.append(
                {
                    "id": identifier,
                    "variant": int(batch["variant"][number]),
                    "rejected": False,
                    "relative_error": float(errors[number]),
                    "observed_bbox_relative_error": float(observed[number]),
                    "target_width_over_height": float(
                        torch.exp(batch["log_ratio"][number])
                    ),
                    "predicted_width_over_height": float(torch.exp(prediction[number])),
                }
            )

    return summarize_aspect(records)


def next_aspect_batch(dataset, order, *, maximum_attempts=8):
    rejected = []

    for _ in range(maximum_attempts):
        batch, failures = collate_foregrounds(
            [dataset[index] for index in order.next_indices()]
        )
        rejected.extend(failures)

        if batch is not None:
            return batch, rejected

    raise RuntimeError(
        f"No valid aspect batch after {maximum_attempts} attempts: {rejected}"
    )


def train_image_aspect(
    manifest,
    boundary_checkpoint,
    output,
    *,
    steps=6000,
    seed=211,
    resume=False,
    native_rgb_root=None,
):
    output = Path(output)

    if not resume and (output.exists() or output.is_symlink()):
        raise FileExistsError("Image-aspect training requires a fresh output directory")

    if type(steps) is not int or steps < 1 or not torch.cuda.is_available():
        raise ValueError("Image-aspect training requires a positive budget and CUDA")

    if native_rgb_root is None:
        raise ValueError(
            "Photo-only aspect training requires verified native RGB frame dimensions"
        )

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    config = ImageAspectConfig()
    training = ImageAspectPages(
        manifest,
        "train",
        seed=seed,
        input_size=config.input_size,
        native_rgb_root=native_rgb_root,
    )
    validation = ImageAspectPages(
        manifest,
        "validation",
        seed=seed,
        input_size=config.input_size,
        boundary_checkpoint=boundary_checkpoint,
        native_rgb_root=native_rgb_root,
    )
    stress_validation = ImageAspectPages(
        manifest,
        "validation",
        seed=seed,
        input_size=config.input_size,
        boundary_checkpoint=boundary_checkpoint,
    )
    model = ImageAspectNet(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=5e-5
    )
    order = BatchOrder(len(training), 8, seed)
    source_root = Path(__file__).resolve().parents[1]
    sources = sorted(source_root.rglob("*.py"))
    metadata = {
        "schema": SCHEMA,
        "config": asdict(config),
        "steps": steps,
        "seed": seed,
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "boundary_checkpoint_sha256": hashlib.sha256(
            Path(boundary_checkpoint).read_bytes()
        ).hexdigest(),
        "training_sources": sorted(
            {entry["source_dataset"] for entry in training.pages.entries}
        ),
        "train_geometries": sorted(
            {entry["geometry_id"] for entry in training.pages.entries}
        ),
        "validation_geometries": sorted(
            {entry["geometry_id"] for entry in validation.pages.entries}
        ),
        "train_source_captures": len(training.pages),
        "validation_source_captures": len(validation.pages),
        "validation_variants_per_capture": 3,
        "augmentation": "30% full-page attempts, 70% material subpage attempts; unsupported training crops retain the original full page",
        "requested_crop_ratio_range": [0.42, 2.4],
        "selection": "capture mean relative error plus 0.25 times anisotropic-stress mean, including all rejections",
        "capture_inputs": ["unmarked RGB photograph"],
        "inference_inputs": [
            "isolated foreground RGB",
            "predicted foreground mask",
            "predicted boundary features",
        ],
        "composition_frame_policy": "native capture proportions restored; isotropic image scaling",
        "native_frame_receipts": training.pages.frame_receipts
        + validation.pages.frame_receipts,
        "stress_protocol": "unchanged square-cache, independent-x/y-scaling compositions",
        "camera_intrinsics_used": False,
        "roi_heatmap_used": False,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "source_sha256": {
            str(path.relative_to(source_root)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sources
        },
    }

    if not resume:
        output.mkdir(parents=True)
        write_json(output / "configuration.json", metadata)

        for path in sources:
            snapshot = output / "source" / path.relative_to(source_root)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())

    best = float("inf")
    best_step = 0
    best_metrics = None
    pages_seen = 0
    rejections = []
    skipped_augmentations = []
    completed_steps = 0
    elapsed_before = 0.0

    if resume:
        completed_steps, recovered = restore_progress(
            output / "latest.pt",
            metadata=metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=training.rng,
        )
        best = recovered["best"]
        best_step = recovered["best_step"]
        best_metrics = recovered["best_metrics"]
        pages_seen = recovered["pages_seen"]
        rejections = recovered["rejections"]
        skipped_augmentations = recovered["skipped_augmentations"]
        elapsed_before = recovered["elapsed_seconds"]

    started = time.perf_counter()

    with (output / "training.jsonl").open("a" if resume else "w") as log:
        for step in range(completed_steps + 1, steps + 1):
            batch, rejected = next_aspect_batch(training, order)
            skipped_augmentations.extend(
                {"step": step, "id": identifier, "reason": reason}
                for identifier, reason in zip(
                    batch["id"], batch["skipped_augmentation"], strict=True
                )
                if reason
            )
            rejections.extend({"step": step, **record} for record in rejected)

            if batch is None:
                raise RuntimeError(
                    "Every training capture was rejected in an aspect batch"
                )

            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                batch["image"].cuda(),
                batch["mask"].cuda(),
                batch["boundary_features"].cuda(),
            )
            loss = F.smooth_l1_loss(prediction, batch["log_ratio"].cuda(), beta=0.1)

            if not torch.isfinite(loss):
                raise FloatingPointError("Image-only aspect training loss is nonfinite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()
            pages_seen += len(batch["image"])

            if step == 1 or step % 100 == 0:
                log.write(
                    json.dumps(
                        {"step": step, "loss": float(loss.detach())}, allow_nan=False
                    )
                    + "\n"
                )
                log.flush()

            if step % 1000 == 0 or step == steps:
                metrics = evaluate_image_aspect(model, validation)
                write_json(output / f"validation-{step}.json", metrics)
                stress = evaluate_image_aspect(model, stress_validation)
                write_json(output / f"stress-validation-{step}.json", stress)
                score = (
                    metrics["all"]["mean_relative_error"]
                    + 0.25 * stress["all"]["mean_relative_error"]
                )

                if score < best:
                    best, best_step, best_metrics = (
                        score,
                        step,
                        {"capture": metrics, "anisotropic_stress": stress},
                    )
                    save_image_aspect_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

                print(
                    json.dumps(
                        {
                            "step": step,
                            **{
                                key: value
                                for key, value in metrics.items()
                                if key != "records"
                            },
                        }
                    ),
                    flush=True,
                )

            if step % 100 == 0 or step == steps:
                save_progress(
                    output / "latest.pt",
                    metadata=metadata,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    order=order,
                    dataset_rng=training.rng,
                    step=step,
                    summary={
                        "best": best,
                        "best_step": best_step,
                        "best_metrics": best_metrics,
                        "pages_seen": pages_seen,
                        "rejections": rejections,
                        "skipped_augmentations": skipped_augmentations,
                        "elapsed_seconds": elapsed_before
                        + time.perf_counter()
                        - started,
                    },
                )

    result = {
        "best_step": best_step,
        "best_validation": best_metrics,
        "duration_seconds": elapsed_before + time.perf_counter() - started,
        "page_compositions_seen": pages_seen,
        "training_rejections": rejections,
        "skipped_augmentations": skipped_augmentations,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "parameters": metadata["parameters"],
    }
    write_json(output / "run.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = train_image_aspect(
        args.manifest,
        args.boundary,
        args.output,
        steps=args.steps,
        resume=args.resume,
        native_rgb_root=args.native_rgb_root,
    )
    summary = {
        key: value
        for key, value in result.items()
        if key
        not in {"best_validation", "training_rejections", "skipped_augmentations"}
    }
    summary["training_rejection_count"] = len(result["training_rejections"])
    summary["skipped_augmentation_count"] = len(result["skipped_augmentations"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
