"""Train recurrent source-coordinate refinement on predicted RGB foregrounds."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.boundary.model import predict_boundary
from oneshotscan.data.foreground import ForegroundPages, collate_foregrounds
from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import (
    native_rgb_path,
    native_validation_composition,
)
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.data.training_state import (
    BatchOrder,
    next_accepted_batch,
    restore_progress,
    save_progress,
)
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.recurrent import (
    RecurrentBackwardNet,
    RecurrentMapConfig,
    save_recurrent_checkpoint,
)
from oneshotscan.geometry.recurrent_inference import predict_recurrent_map


def fold_weights(shape):
    """Give normal-direction changes extra weight while retaining every node."""
    horizontal = shape[..., :, 2:] - shape[..., :, :-2]
    vertical = shape[..., 2:, :] - shape[..., :-2, :]
    horizontal = F.pad(horizontal, (1, 1, 0, 0), mode="replicate")
    vertical = F.pad(vertical, (0, 0, 1, 1), mode="replicate")
    normal = F.normalize(torch.cross(horizontal, vertical, dim=1), dim=1, eps=1e-6)
    change_x = (normal[..., 1:] - normal[..., :-1]).square().sum(1).sqrt()
    change_y = (normal[..., 1:, :] - normal[..., :-1, :]).square().sum(1).sqrt()
    change = F.pad(change_x, (0, 1, 0, 0)) + F.pad(change_y, (0, 0, 0, 1))
    change = F.avg_pool2d(change[:, None], 5, stride=1, padding=2)[:, 0]
    return 1 + 4 * (change / 0.35).clamp(0, 1)


def coordinate_targets(batch, grid_hw):
    source = batch["canonical_xy"].permute(0, 3, 1, 2)
    shape = batch["canonical_xyz"].permute(0, 3, 1, 2)
    source = F.interpolate(source, size=grid_hw, mode="bilinear", align_corners=True)
    shape = F.interpolate(shape, size=grid_hw, mode="bilinear", align_corners=True)
    transform = batch["unit_to_photo"]
    source_xy = source.flatten(2)
    homogeneous = torch.cat((source_xy, torch.ones_like(source_xy[:, :1])), dim=1)
    unit = torch.linalg.solve(transform, homogeneous)
    unit = (unit[:, :2] / unit[:, 2:3]).reshape_as(source)
    photo_wh = batch["photo_hw"][:, [1, 0]].to(source.dtype)
    source_scale = transform[:, :2, :2] * (320 / photo_wh)[:, :, None]
    return unit, shape, source_scale


def mapping_loss(stages, batch):
    target_xy, target_shape, source_scale = coordinate_targets(
        batch, stages[-1].shape[-2:]
    )
    weights = fold_weights(target_shape)
    position_losses = []
    tail_losses = []
    increment_losses = []
    stage_weights = []

    for index, prediction in enumerate(stages):
        delta = torch.einsum(
            "bij,bjhw->bihw", source_scale, prediction[:, :2] - target_xy
        )
        distance = (delta.square().sum(1) + 1e-4).sqrt()
        position_losses.append((distance * weights).sum() / weights.sum())
        tail_count = max(1, int(distance.shape[-2] * distance.shape[-1] * 0.05))
        tail_losses.append(distance.flatten(1).topk(tail_count, dim=1).values.mean())
        horizontal = delta[..., 1:] - delta[..., :-1]
        vertical = delta[..., 1:, :] - delta[..., :-1, :]
        increment_losses.append(horizontal.abs().mean() + vertical.abs().mean())
        stage_weights.append(0.8 ** (len(stages) - index - 1))

    normalizer = sum(stage_weights)
    position = (
        sum(w * loss for w, loss in zip(stage_weights, position_losses)) / normalizer
    )
    tail = sum(w * loss for w, loss in zip(stage_weights, tail_losses)) / normalizer
    increments = (
        sum(w * loss for w, loss in zip(stage_weights, increment_losses)) / normalizer
    )
    shape = F.smooth_l1_loss(stages[-1][:, 2:], target_shape, beta=0.02)
    loss = position + 0.25 * tail + 0.5 * increments + 2 * shape
    return loss, {
        "position_320eq": position,
        "tail_320eq": tail,
        "increments_320eq": increments,
        "relative_shape": shape,
    }


@torch.no_grad()
def validate_native_grid(model, boundary_model, pages, native_rgb_root):
    """Score the raw learned lattice; full rectification is evaluated separately."""
    if len(pages) != 126:
        raise ValueError("Native development selection requires all 126 captures")

    model.eval()
    material = unit_lattice(model.config.grid_hw).reshape(-1, 2)
    pooled_source = []
    pooled_normalized = []
    records = []

    for index, entry in enumerate(pages.entries):
        image, _, reference_xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        record = {"id": entry["id"], "input_hw": list(image.shape[:2])}

        try:
            boundary = predict_boundary(boundary_model, image)
            grid = predict_recurrent_map(model, image, boundary)["xy"]
            right = grid[:-1, 1:] - grid[:-1, :-1]
            down = grid[1:, :-1] - grid[:-1, :-1]
            area = right[..., 0] * down[..., 1] - right[..., 1] * down[..., 0]

            if not (area > 0).all():
                raise ValueError("Raw recurrent coordinate grid folds or overlaps")

            corners = reference_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
            origin = int(np.argmin(corners.sum(axis=-1)))
            reference = np.rot90(reference_xy, origin).copy()
            expected = sample_grid(reference, material).reshape(grid.shape)
            delta = grid - expected
            source = np.linalg.norm(delta, axis=-1).ravel()
            normalized = np.linalg.norm(
                delta * (320 / np.asarray(image.shape[:2][::-1])), axis=-1
            ).ravel()
            record["status"] = "ok"
        except ValueError as error:
            source = np.full(len(material), np.hypot(*image.shape[:2]))
            normalized = np.full(len(material), np.hypot(320, 320))
            record.update(status="rejected", reason=str(error))

        record["source_px"] = distribution(source)
        record["320eq_px"] = distribution(normalized)
        records.append(record)
        pooled_source.extend(source.tolist())
        pooled_normalized.extend(normalized.tolist())

    return {
        "captures": len(records),
        "rejected": sum(record["status"] != "ok" for record in records),
        "source_px_all_captures": distribution(pooled_source),
        "320eq_px_all_captures": distribution(pooled_normalized),
        "metric_scope": "raw model lattice before classical boundary correction",
        "qualifies_end_to_end_target": False,
        "per_sample": records,
    }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_recurrent(
    manifest,
    boundary,
    native_rgb_root,
    output,
    *,
    steps=8000,
    batch_size=4,
    input_size=512,
    iterations=4,
    learning_rate=0.001,
    resume=False,
):
    if not torch.cuda.is_available():
        raise RuntimeError("Recurrent training requires the authorized remote GPU")

    if (
        type(steps) is not int
        or steps < 1
        or type(batch_size) is not int
        or not 1 <= batch_size <= 16
        or not np.isfinite(learning_rate)
        or not 0 < learning_rate <= 0.01
    ):
        raise ValueError("Invalid recurrent training budget or learning rate")

    output = Path(output)

    if not resume and output.exists():
        raise FileExistsError("Recurrent training requires a fresh output directory")

    if resume and not (output / "latest.pt").exists():
        raise FileNotFoundError("Recurrent recovery checkpoint is missing")

    torch.manual_seed(743)
    np.random.seed(743)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.cuda.set_per_process_memory_fraction(0.45)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    config = RecurrentMapConfig(input_size=input_size, iterations=iterations)
    training = ForegroundPages(
        manifest,
        "train",
        input_size=input_size,
        boundary_checkpoint=boundary,
        boundary_device="cuda",
        seed=743,
        isotropic_augmentation=True,
    )
    validation = RGBPages(manifest, "validation", seed=743)
    sources = sorted({entry["source_dataset"] for entry in training.pages.entries})

    if set(sources) != {"doc3d", "uvdoc-raw"}:
        raise ValueError("Recurrent experiments require mixed Doc3D and UVDoc training")

    train_groups = {entry["geometry_id"] for entry in training.pages.entries}
    validation_groups = {entry["geometry_id"] for entry in validation.entries}

    if len(validation) != 126 or train_groups & validation_groups:
        raise ValueError(
            "Require all 126 held-out captures and disjoint geometry groups"
        )

    native_rgb_root = Path(native_rgb_root).resolve()

    for index in range(len(validation)):
        native_rgb_path(validation, index, native_rgb_root)

    model = RecurrentBackwardNet(config).cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=learning_rate * 0.05
    )
    order = BatchOrder(len(training), batch_size, 743)
    source_root = Path(__file__).resolve().parents[1]
    metadata = {
        "training_sources": sources,
        "manifest_sha256": sha256(manifest),
        "boundary_sha256": sha256(boundary),
        "source_sha256": {
            str(path.relative_to(source_root)): sha256(path)
            for path in sorted(source_root.rglob("*.py"))
        },
        "config": asdict(config),
        "steps": steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": 743,
        "input_contract": "ordinary unmarked RGB and its RGB-predicted boundary",
        "training_boundary": "predicted",
        "training_composition": "isotropic augmentation in the verified cached frame",
        "selection_frame": "all 126 original native captures; isotropic augmentation",
        "selection_metric": "raw grid source-pixel p95, then median; failures included",
        "end_to_end_qualification": "requires the unchanged complete native rectification evaluator",
        "train_geometries": sorted(train_groups),
        "validation_geometries": sorted(validation_groups),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    output.mkdir(parents=True, exist_ok=resume)

    if not resume:
        write_json(output / "metadata.json", metadata)

    first_step = 1
    best_score = (float("inf"), float("inf"))
    best_step = 0
    rejections = []
    seen_sources = Counter()
    seen_ids = set()
    samples_seen = 0
    elapsed_before = 0.0

    if resume:
        completed_step, recovered = restore_progress(
            output / "latest.pt",
            metadata=metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=training.pages.rng,
        )
        first_step = completed_step + 1
        best_score = tuple(recovered["best_score"])
        best_step = recovered["best_step"]
        rejections = recovered["rejections"]
        seen_sources.update(recovered["seen_sources"])
        seen_ids.update(recovered["seen_ids"])
        samples_seen = recovered["samples_seen"]
        elapsed_before = recovered["elapsed_seconds"]

    started = time.perf_counter()

    with (output / "train.jsonl").open("a" if resume else "w") as log:
        for step in range(first_step, steps + 1):

            def record_rejection(item):
                record = {"step": step, **item}
                rejections.append(record)
                log.write(json.dumps({"event": "capture_rejected", **record}) + "\n")
                log.flush()

            batch = next_accepted_batch(
                training, order, collate_foregrounds, record_rejection=record_rejection
            )
            samples_seen += len(batch["image"])
            seen_sources.update(batch["source_dataset"])
            seen_ids.update(batch["id"])
            tensors = {
                name: value.cuda() if torch.is_tensor(value) else value
                for name, value in batch.items()
            }
            model.train()
            stages = model.refine(model.encode(tensors["image"], tensors["mask"]))
            loss, components = mapping_loss(stages, tensors)

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite recurrent training objective")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {
                    "step": step,
                    "loss": float(loss.detach()),
                    **{
                        name: float(value.detach())
                        for name, value in components.items()
                    },
                }
                log.write(json.dumps(record) + "\n")
                log.flush()

            if step % 1000 == 0 or step == steps:
                result = validate_native_grid(
                    model, training.boundary, validation, native_rgb_root
                )
                write_json(output / f"validation-{step}.json", result)
                native = result["source_px_all_captures"]
                score = (native["p95"], native["median"])
                log.write(
                    json.dumps(
                        {
                            "step": step,
                            "validation": {
                                key: value
                                for key, value in result.items()
                                if key != "per_sample"
                            },
                        }
                    )
                    + "\n"
                )
                log.flush()
                print(
                    json.dumps(
                        {
                            "step": step,
                            "raw_native_grid": native,
                            "rejected": result["rejected"],
                        }
                    ),
                    flush=True,
                )

                if score < best_score:
                    best_score, best_step = score, step
                    save_recurrent_checkpoint(
                        output / "best.pt",
                        model,
                        {
                            **metadata,
                            "best_step": step,
                            "best_validation": {
                                key: value
                                for key, value in result.items()
                                if key != "per_sample"
                            },
                        },
                    )

            if step % 100 == 0 or step == steps:
                save_progress(
                    output / "latest.pt",
                    metadata=metadata,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    order=order,
                    dataset_rng=training.pages.rng,
                    step=step,
                    summary={
                        "best_score": best_score,
                        "best_step": best_step,
                        "rejections": rejections,
                        "seen_sources": dict(seen_sources),
                        "seen_ids": sorted(seen_ids),
                        "samples_seen": samples_seen,
                        "elapsed_seconds": elapsed_before
                        + time.perf_counter()
                        - started,
                    },
                )

    summary = {
        "best_step": best_step,
        "best_raw_native_grid_p95_source_px": best_score[0],
        "best_raw_native_grid_median_source_px": best_score[1],
        "samples_seen": samples_seen,
        "unique_training_ids_seen": len(seen_ids),
        "seen_sources": dict(seen_sources),
        "training_rejections": rejections,
        "parameters": metadata["parameters"],
        "duration_seconds": elapsed_before + time.perf_counter() - started,
        "duration_seconds_this_invocation": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "qualifies_end_to_end_target": False,
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    result = train_recurrent(**vars(arguments))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
