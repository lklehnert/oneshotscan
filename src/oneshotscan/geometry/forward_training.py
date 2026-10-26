"""Train image-to-paper point queries with uniform or learned-ROI sampling."""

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

from oneshotscan.data.foreground import ForegroundPages, collate_foregrounds
from oneshotscan.data.io import write_json
from oneshotscan.data.training_state import (
    BatchOrder,
    next_accepted_batch,
    restore_progress,
    save_progress,
)
from oneshotscan.geometry.forward_query import (
    ForwardQueryConfig,
    ImageToPaperNet,
    SCHEMA,
    load_forward_checkpoint,
    save_forward_checkpoint,
)
from oneshotscan.geometry.latent_query import material_queries, sample_latent_field
from oneshotscan.roi.model import load_roi_checkpoint
from oneshotscan.roi.sampling import sample_image_queries


def training_queries(batch, count, *, roi_model=None, generator=None):
    """Annotation support limits training labels; learned RGB scores weight draws."""
    support = batch["label_support"].float()
    # A two-pixel support erosion covers jitter and the adjacent query taps.
    valid = 1 - F.max_pool2d(1 - support, 5, stride=1, padding=2)
    valid[:, :, :2] = 0
    valid[:, :, -2:] = 0
    valid[:, :, :, :2] = 0
    valid[:, :, :, -2:] = 0
    valid = valid > 0.999

    if roi_model is None:
        scores = valid.float()
        fraction = 1.0
    else:
        device = next(roi_model.parameters()).device

        with torch.inference_mode():
            predicted = roi_model(batch["image"].to(device), batch["mask"].to(device))

        scores = predicted.cpu() * valid
        fraction = 0.25

    return sample_image_queries(
        scores[:, 0],
        valid[:, 0],
        count,
        uniform_fraction=fraction,
        generator=generator,
    )


def supported_mean(values, support):
    """Average only observed coordinates, including their vector channels."""
    values = torch.where(support[..., None], values, torch.zeros_like(values))
    count = support.sum().clamp_min(1) * values.shape[-1]
    return values.sum() / count


def forward_training_loss(model, batch, image_xy, *, device, loss_mode="standard"):
    image_xy = image_xy.to(device)
    height, width = batch["material_uv"].shape[-2:]
    if loss_mode not in {"standard", "jacobian"}:
        raise ValueError("Unknown coordinate training loss")

    scales = (1,) if loss_mode == "standard" else (1, 4, 12)
    parts = [image_xy]

    for scale in scales:
        parts.extend(
            (
                (image_xy + image_xy.new_tensor([scale / (width - 1), 0])).clamp_max(1),
                (image_xy + image_xy.new_tensor([0, scale / (height - 1)])).clamp_max(
                    1
                ),
            )
        )

    neighbors = torch.cat(parts, dim=1)
    material = batch["material_uv"].to(device)
    expected_uv = sample_latent_field(material, neighbors).detach().clamp(0, 1)
    support_field = batch.get("label_support", batch["mask"]).to(device).float()
    support = sample_latent_field(support_field, neighbors)[..., 0] >= 1 - 1e-6
    expected_uv = torch.where(
        support[..., None], expected_uv, torch.zeros_like(expected_uv)
    )
    shape_field = batch["canonical_xyz"].permute(0, 3, 1, 2).to(device)
    expected_shape = sample_latent_field(shape_field, expected_uv).detach()
    predicted_uv, predicted_shape = model(
        batch["image"].to(device), batch["mask"].to(device), neighbors
    )
    position = supported_mean(
        F.smooth_l1_loss(predicted_uv, expected_uv, beta=0.02, reduction="none"),
        support,
    )
    shape = supported_mean(
        F.smooth_l1_loss(predicted_shape, expected_shape, beta=0.02, reduction="none"),
        support,
    )
    predicted_parts = predicted_uv.split(image_xy.shape[1], dim=1)
    expected_parts = expected_uv.split(image_xy.shape[1], dim=1)
    origin, right, down = predicted_parts[:3]
    expected_origin, expected_right, expected_down = expected_parts[:3]
    support_parts = support.split(image_xy.shape[1], dim=1)
    increments = supported_mean(
        ((right - origin) - (expected_right - expected_origin)).abs(),
        support_parts[0] & support_parts[1],
    )
    increments = increments + supported_mean(
        ((down - origin) - (expected_down - expected_origin)).abs(),
        support_parts[0] & support_parts[2],
    )
    loss = position + 0.5 * increments + 0.2 * shape
    metrics = {
        "position": float(position.detach()),
        "increments": float(increments.detach()),
        "shape": float(shape.detach()),
    }

    if loss_mode == "jacobian":
        derivative_terms = []

        for number, scale in enumerate(scales):
            for axis in (0, 1):
                index = 1 + 2 * number + axis
                # Normalize by query spacing so the derivative term does not
                # vanish merely because neighboring queries are close together.
                spacing = scale / ((width if axis == 0 else height) - 1)
                derivative_terms.append(
                    supported_mean(
                        F.smooth_l1_loss(
                            (predicted_parts[index] - origin) / spacing,
                            (expected_parts[index] - expected_origin) / spacing,
                            beta=0.2,
                            reduction="none",
                        ),
                        support_parts[0] & support_parts[index],
                    )
                )

        derivative = torch.stack(derivative_terms).mean()
        source_field = batch["canonical_xy"].permute(0, 3, 1, 2).to(device)
        predicted_source = sample_latent_field(source_field, predicted_uv)
        expected_source = sample_latent_field(source_field, expected_uv).detach()
        photo_hw = batch.get("photo_hw")
        source_scale = 320

        if photo_hw is not None:
            source_scale = photo_hw.to(device=device, dtype=predicted_source.dtype)

            if source_scale.shape != (len(predicted_source), 2):
                raise ValueError(
                    "Cycle supervision needs source height/width per photo"
                )

            if not torch.isfinite(source_scale).all() or (source_scale < 2).any():
                raise ValueError("Cycle supervision needs finite source dimensions")

            source_scale = source_scale[:, [1, 0]][:, None, :]

        cycle = supported_mean(
            F.smooth_l1_loss(
                predicted_source / source_scale,
                expected_source / source_scale,
                beta=0.01,
                reduction="none",
            ),
            support,
        )
        loss = loss + 0.01 * derivative + 0.5 * cycle
        metrics.update(
            {
                "normalized_derivative": float(derivative.detach()),
                "source_cycle": float(cycle.detach()),
            }
        )

    return loss, metrics


def evaluate_forward(model, dataset):
    """Score at a fixed material lattice; annotation positions are scoring queries."""
    model.eval()
    device = next(model.parameters()).device
    nominal = material_queries((45, 31), device=device)
    all_errors = []
    records = []

    for batch, rejected in DataLoader(
        dataset, batch_size=8, num_workers=0, collate_fn=collate_foregrounds
    ):
        for item in rejected:
            records.append(item)
            all_errors.extend([320.0] * (45 * 31))

        if batch is None:
            continue

        source_field = batch["canonical_xy"].permute(0, 3, 1, 2).to(device)
        source_queries = sample_latent_field(source_field, nominal)
        transforms = torch.linalg.inv(batch["unit_to_photo"].to(device))
        homogeneous = torch.cat(
            (source_queries, torch.ones_like(source_queries[..., :1])), -1
        )
        local = homogeneous @ transforms.transpose(1, 2)
        local = local[..., :2] / local[..., 2:]
        inside = ((local >= 0) & (local <= 1)).all(-1)

        with torch.inference_mode():
            predicted, _ = model(
                batch["image"].to(device), batch["mask"].to(device), local.clamp(0, 1)
            )
            errors = torch.linalg.vector_norm(predicted - nominal, dim=-1) * 320
            errors[~inside] = 320

        for identifier, error in zip(batch["id"], errors.cpu().numpy(), strict=True):
            all_errors.extend(error.tolist())
            records.append(
                {
                    "id": identifier,
                    "rejected": False,
                    "paper_frame_median": float(np.median(error)),
                    "paper_frame_p95": float(np.quantile(error, 0.95)),
                }
            )

    errors = np.asarray(all_errors)
    return {
        "captures": len(dataset),
        "rejected_captures": sum(r["rejected"] for r in records),
        "paper_frame_median": float(np.median(errors)),
        "paper_frame_p95": float(np.quantile(errors, 0.95)),
        "paper_frame_recall_3px": float((errors <= 3).mean()),
        "metric_frame": "normalized paper UV multiplied by 320; NOT source-photo pixels",
        "metric_grid_hw": [45, 31],
        "rejected_node_error": 320,
        "boundary_input": "predicted from ordinary RGB",
        "records": records,
    }


def train_forward(
    manifest,
    boundary_checkpoint,
    output,
    *,
    roi_checkpoint=None,
    steps=8000,
    queries=512,
    seed=131,
    image_backbone="residual",
    pyramid_context=False,
    spatial_refinement=False,
    input_size=256,
    fold_checkpoint=None,
    loss_mode="standard",
    init_checkpoint=None,
    learning_rate=0.001,
    resume=False,
    training_boundary="annotation",
):
    output = Path(output)

    if not resume and (output.exists() or output.is_symlink()):
        raise FileExistsError("Forward training needs a fresh output directory")

    if type(steps) is not int or steps < 1 or type(queries) is not int or queries < 1:
        raise ValueError("Forward training needs positive step and query counts")

    if training_boundary not in {"annotation", "predicted"}:
        raise ValueError("Training boundary must be annotation or predicted")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if not torch.cuda.is_available():
        raise RuntimeError("Forward training requires CUDA; CPU fallback is disabled")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    fold_detector = None
    fold_metadata = None

    if fold_checkpoint is not None:
        fold_detector, fold_metadata = load_roi_checkpoint(fold_checkpoint)

        if fold_metadata.get("target_mode") != "normal-turn":
            raise ValueError("The third encoder requires physical-fold supervision")

    config = ForwardQueryConfig(
        input_size=input_size,
        spatial_refinement=spatial_refinement,
        image_backbone=image_backbone,
        pyramid_context=pyramid_context,
        fold_latent=64 if fold_detector is not None else 0,
        fold_width=12 if fold_detector is None else fold_detector.config.width,
        fold_smoothing_kernel=(
            3 if fold_detector is None else fold_detector.config.smoothing_kernel
        ),
    )
    training = ForegroundPages(
        manifest,
        "train",
        input_size=config.input_size,
        seed=seed,
        boundary_checkpoint=(
            boundary_checkpoint if training_boundary == "predicted" else None
        ),
        boundary_device="cuda" if training_boundary == "predicted" else "cpu",
    )
    validation = ForegroundPages(
        manifest,
        "validation",
        input_size=config.input_size,
        boundary_checkpoint=boundary_checkpoint,
        seed=seed,
    )
    model = ImageToPaperNet(config).cuda()

    if init_checkpoint is not None:
        initialize_forward(model, init_checkpoint)

    if fold_detector is not None:
        model.fold_detector.load_state_dict(fold_detector.state_dict(), strict=True)

    roi = None

    if roi_checkpoint is not None:
        roi, roi_metadata = load_roi_checkpoint(roi_checkpoint)

        if (
            roi_metadata.get("manifest_sha256")
            != hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
        ):
            raise ValueError(
                "ROI checkpoint must use this split-disjoint training corpus"
            )

        roi.cuda().eval().requires_grad_(False)

    if not 0 < learning_rate <= 0.01 or loss_mode not in {"standard", "jacobian"}:
        raise ValueError("Invalid coordinate learning rate or loss mode")

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=5e-5
    )
    order = BatchOrder(len(training), 8, seed)
    generator = torch.Generator().manual_seed(seed + 2000)
    source_root = Path(__file__).resolve().parents[1]
    source_paths = sorted(source_root.rglob("*.py"))
    metadata = {
        "schema": SCHEMA,
        "config": asdict(config),
        "seed": seed,
        "steps": steps,
        "queries_per_page": queries,
        "neighbor_queries_per_origin": 2 if loss_mode == "standard" else 6,
        "loss_mode": loss_mode,
        "learning_rate": learning_rate,
        "initial_checkpoint_sha256": (
            None
            if init_checkpoint is None
            else hashlib.sha256(Path(init_checkpoint).read_bytes()).hexdigest()
        ),
        "fold_checkpoint_sha256": (
            None
            if fold_checkpoint is None
            else hashlib.sha256(Path(fold_checkpoint).read_bytes()).hexdigest()
        ),
        "fold_condition": (
            "RGB-predicted field; frozen detector" if fold_metadata else None
        ),
        "sampling": (
            "uniform foreground" if roi is None else "25% uniform + 75% learned ROI"
        ),
        "roi_checkpoint_sha256": (
            None
            if roi is None
            else hashlib.sha256(Path(roi_checkpoint).read_bytes()).hexdigest()
        ),
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "training_boundary": training_boundary,
        "maximum_rejected_batches_per_optimizer_step": 32,
        "boundary_checkpoint_sha256": hashlib.sha256(
            Path(boundary_checkpoint).read_bytes()
        ).hexdigest(),
        "training_sources": sorted(
            {e["source_dataset"] for e in training.pages.entries}
        ),
        "train_geometries": sorted({e["geometry_id"] for e in training.pages.entries}),
        "validation_geometries": sorted(
            {e["geometry_id"] for e in validation.pages.entries}
        ),
        "train_samples": len(training),
        "validation_samples": len(validation),
        "parameters": sum(p.numel() for p in model.parameters()),
        "inference_inputs": [
            "isolated foreground RGB",
            "predicted mask",
            "IMAGE xy queries",
        ],
        "output_coordinates": "PAPER UV in [0, 1]",
        "selection": "pooled fixed-45x31 forward paper-frame p95 including rejections",
        "image_reconstruction_loss": False,
        "source_sha256": {
            str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_paths
        },
    }
    if not resume:
        output.mkdir(parents=True)
        write_json(output / "configuration.json", metadata)

        for path in source_paths:
            snapshot = output / "source" / path.relative_to(source_root)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())

    best = float("inf")
    best_step = 0
    best_metrics = None
    pages_seen = 0
    rejections = []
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
            dataset_rng=training.pages.rng,
            query_generator=generator,
        )
        best = recovered["best"]
        best_step = recovered["best_step"]
        best_metrics = recovered["best_metrics"]
        pages_seen = recovered["pages_seen"]
        rejections = recovered["rejections"]
        elapsed_before = recovered["elapsed_seconds"]

    started = time.perf_counter()

    with (output / "training.jsonl").open("a" if resume else "w") as log:
        for step in range(completed_steps + 1, steps + 1):

            def record_rejection(item):
                record = {"step": step, **item}
                rejections.append(record)
                log.write(json.dumps({"event": "capture_rejected", **record}) + "\n")
                log.flush()

            batch = next_accepted_batch(
                training,
                order,
                collate_foregrounds,
                record_rejection=record_rejection,
            )

            image_xy = training_queries(
                batch, queries, roi_model=roi, generator=generator
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, components = forward_training_loss(
                model, batch, image_xy, device="cuda", loss_mode=loss_mode
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite forward-query training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()
            pages_seen += len(batch["image"])

            if step == 1 or step % 100 == 0:
                log.write(
                    json.dumps(
                        {"step": step, "loss": float(loss.detach()), **components},
                        allow_nan=False,
                    )
                    + "\n"
                )
                log.flush()

            if step % 1000 == 0 or step == steps:
                metrics = evaluate_forward(model, validation)
                write_json(output / f"validation-{step}.json", metrics)

                if metrics["paper_frame_p95"] < best:
                    best, best_step, best_metrics = (
                        metrics["paper_frame_p95"],
                        step,
                        metrics,
                    )
                    save_forward_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

                print(
                    json.dumps(
                        {"step": step, "paper_frame_p95": metrics["paper_frame_p95"]}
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
                    dataset_rng=training.pages.rng,
                    step=step,
                    query_generator=generator,
                    summary={
                        "best": best,
                        "best_step": best_step,
                        "best_metrics": best_metrics,
                        "pages_seen": pages_seen,
                        "rejections": rejections,
                        "elapsed_seconds": elapsed_before
                        + time.perf_counter()
                        - started,
                    },
                )

    result = {
        "best_step": best_step,
        "best_validation": best_metrics,
        "duration_seconds": elapsed_before + time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "page_compositions_seen": pages_seen,
        "origin_queries_sampled": pages_seen * queries,
        "coordinate_evaluations": pages_seen
        * queries
        * (3 if loss_mode == "standard" else 7),
        "training_rejections": rejections,
        "parameters": metadata["parameters"],
    }
    write_json(output / "run.json", result)
    return result


def initialize_forward(model, checkpoint):
    """Copy compatible trained weights and explicitly initialize new branches."""
    previous, _ = load_forward_checkpoint(checkpoint)
    source = previous.state_dict()
    target = model.state_dict()
    copied = []

    for name, value in source.items():
        if name in target and target[name].shape == value.shape:
            target[name] = value
            copied.append(name)

    if "condition.weight" not in copied:
        old_weight = source["condition.weight"]
        new_weight = target["condition.weight"]

        if old_weight.shape[0] != new_weight.shape[0] or (
            old_weight.shape[1] > new_weight.shape[1]
        ):
            raise ValueError("Incompatible warm-start conditioning dimensions")

        new_weight.zero_()
        new_weight[:, : old_weight.shape[1]] = old_weight

    model.load_state_dict(target, strict=True)

    if model.fold_projection is not None and "fold_projection.weight" not in source:
        nn = torch.nn
        nn.init.zeros_(model.fold_projection.weight)
        nn.init.zeros_(model.fold_projection.bias)

    if len(copied) < len(source) - 1:
        raise ValueError("Warm start would discard existing coordinate weights")

    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--roi")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--queries", type=int, default=512)
    parser.add_argument(
        "--image-backbone", choices=("depthwise", "residual"), default="residual"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pyramid-context", action="store_true")
    parser.add_argument("--spatial-refinement", action="store_true")
    parser.add_argument(
        "--input-size", type=int, choices=(128, 256, 384, 512), default=256
    )
    parser.add_argument("--fold")
    parser.add_argument(
        "--loss-mode", choices=("standard", "jacobian"), default="standard"
    )
    parser.add_argument("--init")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--training-boundary", choices=("annotation", "predicted"), default="annotation"
    )
    args = parser.parse_args()
    result = train_forward(
        args.manifest,
        args.boundary,
        args.output,
        roi_checkpoint=args.roi,
        steps=args.steps,
        queries=args.queries,
        image_backbone=args.image_backbone,
        pyramid_context=args.pyramid_context,
        spatial_refinement=args.spatial_refinement,
        input_size=args.input_size,
        fold_checkpoint=args.fold,
        loss_mode=args.loss_mode,
        init_checkpoint=args.init,
        learning_rate=args.learning_rate,
        resume=args.resume,
        training_boundary=args.training_boundary,
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "best_validation"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
