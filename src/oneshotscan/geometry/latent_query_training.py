"""Train continuous material queries with jointly supervised RGB/boundary encoders."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oneshotscan.geometry.compact_grid_training import GridPages, evaluate_compact
from oneshotscan.data.io import write_json
from oneshotscan.geometry.latent_query import (
    DualEncoderQueryNet,
    QueryConfig,
    SCHEMA,
    save_query_checkpoint,
    sample_latent_field,
)


def sample_material_field(field, uv):
    """Bilinear labels on the closed material square, with deterministic gathers."""
    if (
        field.ndim != 4
        or uv.ndim != 3
        or uv.shape[-1] != 2
        or uv.shape[0] not in (1, field.shape[0])
        or min(field.shape[-2:]) < 2
    ):
        raise ValueError("Sampling needs BCHW fields and BQ2 material queries")

    if not torch.isfinite(uv).all() or ((uv < 0) | (uv > 1)).any():
        raise ValueError("Material queries must be finite and inside [0, 1]")

    return sample_latent_field(field, uv)


def curvature_weights(target_xy):
    """Supervised curvature proxy for a training-only sampling ablation."""
    if target_xy.ndim != 4 or target_xy.shape[1] != 2:
        raise ValueError("Curvature sampling requires B2HW coordinate labels")

    if min(target_xy.shape[-2:]) < 3 or not torch.isfinite(target_xy).all():
        raise ValueError("Curvature labels must be finite and at least 3 by 3")

    height, width = target_xy.shape[-2:]
    horizontal = torch.diff(target_xy, n=2, dim=3) * (width - 1) ** 2
    vertical = torch.diff(target_xy, n=2, dim=2) * (height - 1) ** 2
    horizontal = F.pad(horizontal.square().sum(1).sqrt(), (1, 1, 0, 0))
    vertical = F.pad(vertical.square().sum(1).sqrt(), (0, 0, 1, 1))
    weights = (horizontal + vertical).flatten(1)
    return weights + 0.01 * weights.mean(1, keepdim=True) + 1e-6


def sample_queries(target_xy, count, *, importance_fraction=0.0, generator=None):
    """Mix uniform coverage with jittered curvature-weighted training queries."""
    if (
        not isinstance(count, int)
        or isinstance(count, bool)
        or count < 1
        or not math.isfinite(importance_fraction)
        or not 0 <= importance_fraction <= 0.75
    ):
        raise ValueError("Query count must be positive and importance in [0, .75]")

    labels = target_xy.detach().cpu()
    batch, _, height, width = labels.shape
    queries = torch.rand(batch, count, 2, generator=generator)
    weighted_count = int(count * importance_fraction)

    if weighted_count:
        indices = torch.multinomial(
            curvature_weights(labels),
            weighted_count,
            replacement=True,
            generator=generator,
        )
        column = indices % width
        row = torch.div(indices, width, rounding_mode="floor")
        jitter = torch.rand(batch, weighted_count, 2, generator=generator) - 0.5
        selected = torch.stack((column, row), dim=-1).float() + jitter
        selected = selected / selected.new_tensor([width - 1, height - 1])
        queries[:, -weighted_count:] = selected.clamp(0, 1)

    return queries.to(device=target_xy.device, dtype=target_xy.dtype)


def query_training_loss(model, image, target_xy, target_shape, uv):
    """Supervise values and adjacent material increments through both encoders."""
    height, width = target_xy.shape[-2:]
    offset_x = uv.new_tensor([1 / (width - 1), 0])
    offset_y = uv.new_tensor([0, 1 / (height - 1)])
    neighbors = torch.cat(
        (uv, (uv + offset_x).clamp_max(1), (uv + offset_y).clamp_max(1)), dim=1
    )
    predicted_xy, predicted_shape = model(image, neighbors)
    expected_xy = sample_material_field(target_xy, neighbors)
    expected_shape = sample_material_field(target_shape, neighbors)
    position = F.smooth_l1_loss(predicted_xy, expected_xy, beta=0.02)
    shape = F.smooth_l1_loss(predicted_shape, expected_shape, beta=0.02)
    origin, right, down = predicted_xy.chunk(3, dim=1)
    expected_origin, expected_right, expected_down = expected_xy.chunk(3, dim=1)
    increments = F.l1_loss(right - origin, expected_right - expected_origin)
    increments = increments + F.l1_loss(down - origin, expected_down - expected_origin)
    total = position + 0.5 * increments + 0.2 * shape
    return total, {
        "position": float(position.detach()),
        "increments": float(increments.detach()),
        "shape": float(shape.detach()),
    }


def train_queries(
    manifest,
    boundary_checkpoint,
    output,
    *,
    steps=8000,
    seed=131,
    queries=512,
    importance_fraction=0.0,
    learning_rate=0.001,
    local_context=False,
    image_backbone="depthwise",
):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Query training needs a fresh output directory")

    if (
        not isinstance(steps, int)
        or isinstance(steps, bool)
        or steps < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Query training needs positive steps and learning rate")

    sample_queries(
        torch.zeros(1, 2, 3, 3), queries, importance_fraction=importance_fraction
    )

    # CuBLAS must be configured before this process initializes CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if not torch.cuda.is_available():
        raise RuntimeError("Query training requires CUDA; no CPU fallback is used")

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    config = QueryConfig(local_context=local_context, image_backbone=image_backbone)
    training = GridPages(manifest, "train", seed=seed, grid_hw=config.grid_hw)
    validation = GridPages(
        manifest,
        "validation",
        boundary_checkpoint=boundary_checkpoint,
        device="cuda",
        seed=seed,
        grid_hw=config.grid_hw,
    )
    model = DualEncoderQueryNet(config).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        steps,
        eta_min=learning_rate * 0.05,
    )
    loader = DataLoader(
        training,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    query_generator = torch.Generator().manual_seed(seed + 2000)
    sources = sorted({entry["source_dataset"] for entry in training.pages.entries})
    metadata = {
        "schema": SCHEMA,
        "config": config.to_dict(),
        "training_sources": sources,
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "boundary_checkpoint_sha256": hashlib.sha256(
            Path(boundary_checkpoint).read_bytes()
        ).hexdigest(),
        "train_geometries": [entry["geometry_id"] for entry in training.pages.entries],
        "validation_geometries": [
            entry["geometry_id"] for entry in validation.pages.entries
        ],
        "train_samples": len(training),
        "validation_samples": len(validation.pages),
        "parameters": sum(value.numel() for value in model.parameters()),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).with_name("latent_query.py"),
                Path(__file__).with_name("compact_grid_training.py"),
                (Path(__file__).resolve().parents[1] / "data/rgb_data.py"),
            )
        },
        "device_name": torch.cuda.get_device_name(),
        "seed": seed,
        "steps": steps,
        "queries_per_page": queries,
        "neighbor_queries_per_origin": 2,
        "importance_fraction": importance_fraction,
        "importance_source": "supervised target curvature; training only",
        "learning_rate": learning_rate,
        "selection": "common 45x31 source-pixel p95 with predicted RGB boundaries",
        "image_reconstruction_loss": False,
        "inference_inputs": ["ordinary RGB", "predicted page mask", "material queries"],
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    source = output / "source"
    source.mkdir()

    for name in metadata["source_sha256"]:
        path = Path(__file__).with_name(name)
        (source / name).write_bytes(path.read_bytes())

    best = float("inf")
    best_step = 0
    best_validation = None
    started = time.perf_counter()
    page_compositions_seen = 0
    origin_queries_sampled = 0

    with (output / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            uv = sample_queries(
                batch["xy"],
                queries,
                importance_fraction=importance_fraction,
                generator=query_generator,
            ).cuda()
            page_compositions_seen += len(batch["xy"])
            origin_queries_sampled += len(batch["xy"]) * queries
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, components = query_training_loss(
                model,
                batch["image"].cuda(),
                batch["xy"].cuda(),
                batch["xyz"].cuda(),
                uv,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite continuous-query training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, "loss": float(loss.detach()), **components}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % 1000 == 0 or step == steps:
                evaluation = evaluate_compact(model, validation, device="cuda")
                write_json(output / f"validation-{step}.json", evaluation)
                print(json.dumps({"step": step, "validation": evaluation}), flush=True)

                if evaluation["source_pixel_p95"] < best:
                    best = evaluation["source_pixel_p95"]
                    best_step = step
                    best_validation = evaluation
                    save_query_checkpoint(
                        output / "best.pt",
                        model,
                        {**metadata, "step": step, "validation": evaluation},
                    )

    save_query_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
    report = {
        **metadata,
        "best_step": best_step,
        "page_compositions_seen": page_compositions_seen,
        "origin_queries_sampled": origin_queries_sampled,
        "training_coordinate_evaluations": 3 * origin_queries_sampled,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=131)
    parser.add_argument("--queries", type=int, default=512)
    parser.add_argument("--importance-fraction", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--local-context", action="store_true")
    parser.add_argument(
        "--image-backbone", choices=("depthwise", "residual"), default="depthwise"
    )
    arguments = parser.parse_args()
    report = train_queries(**vars(arguments))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "best_step",
                    "best_validation",
                    "parameters",
                    "duration_seconds",
                    "cuda_peak_allocated_bytes",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
