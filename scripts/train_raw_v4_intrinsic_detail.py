"""Train a source-resolution illumination residual on frozen V4 light priors."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from research.raw_v4_methods.intrinsic import load_intrinsic, uses_context
from research.raw_v4_methods.intrinsic_detail import DetailHead, RefinedIntrinsic
from research.raw_v4_methods.intrinsic_model import (
    masked_mean,
    training_objective,
    with_context,
)
from scripts.adapt_raw_v4_intrinsic import training_data
from scripts.evaluate_raw_v4_regional import sha256
from scripts.train_raw_v4_intrinsic import batch, corpus


@torch.no_grad()
def cache_prior(model, dataset, context):
    priors = []
    for start in range(0, len(dataset[0]), 8):
        image, mask, _, _ = batch(dataset, slice(start, start + 8))
        prior = model.prior(with_context(image, mask, enabled=context), mask)
        priors.append(prior.half())

    return (*dataset, torch.cat(priors))


def subset(dataset, indices, rng=None, edge=128):
    if rng is None:
        image, mask, target_gain, target_rgb = batch(dataset[:4], indices)
        return image, mask, target_gain, target_rgb, dataset[-1][indices].float()

    side = dataset[0].shape[-1]
    origins = rng.integers(0, side - edge + 1, size=(len(indices), 2))
    result = []
    for i, (y, x) in zip(indices, origins, strict=True):
        crop = np.s_[i, :, y : y + edge, x : x + edge]
        result.append(tuple(array[crop] for array in dataset))

    image, mask, target_gain, target_rgb, prior = (
        torch.stack(values).float() for values in zip(*result, strict=True)
    )
    return image / 255, mask, target_gain, target_rgb / 255, prior


def detail_weights(truth, mask):
    def average(values):
        return F.avg_pool2d(values, kernel_size=13, stride=1, padding=6)

    smooth = average(truth * mask) / average(mask).clamp_min(0.03)
    return (((truth - smooth).mean(dim=1, keepdim=True) - 0.04) / 0.24).clamp(
        0, 1
    ) * mask


@torch.inference_mode()
def validate(model, dataset, context, *, synthetic):
    model.eval()
    stats = torch.zeros((2, 4), dtype=torch.float64, device="cuda")
    mass = torch.zeros(3, dtype=torch.float64, device="cuda")
    for start in range(0, len(dataset[0]), 4):
        image, mask, gain, _, prior = subset(dataset, slice(start, start + 4))
        presented = with_context(image, mask, enabled=context)
        with torch.autocast("cuda"):
            refined = model.detail(presented, mask, prior)

        detail = detail_weights(gain, mask)
        clean = (gain.amax(dim=1, keepdim=True) <= 1e-5) * mask
        mass += torch.stack((mask.sum(), detail.sum(), clean.sum())).double()
        for index, field in enumerate((prior, refined)):
            error = (field - gain).abs().mean(dim=1, keepdim=True)
            stats[index, 0] += (error * mask).sum()
            stats[index, 1] += (error * detail).sum()
            stats[index, 2] += (field.mean(dim=1, keepdim=True) * clean).sum()
            stats[index, 3] += (
                (field - prior).abs().mean(dim=1, keepdim=True) * mask
            ).sum()

    result = (stats / mass.clamp_min(1)[[0, 1, 2, 0]]).cpu().tolist()
    keys = ("log_mae", "detail_log_mae", "clean_gain", "prior_delta")
    baseline, refined = (dict(zip(keys, row, strict=True)) for row in result)
    cost = refined["log_mae"] + 0.35 * refined["clean_gain"]
    if synthetic:
        cost += 0.55 * refined["detail_log_mae"]

    return {"prior": baseline, "refined": refined, "cost": cost}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, default=Path("data/paired-shadow-research/kligler.zip")
    )
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")

    checkpoint = torch.load(args.initial, map_location="cpu", weights_only=True)
    if "detail_width" in checkpoint:
        parser.error("The initial checkpoint must be a coarse model")

    base, base_edge, mode = load_intrinsic(args.initial, "cuda")
    edge = 2 * base_edge
    if not 256 <= edge <= 512:
        parser.error("Expected a coarse source raster between 128 and 256 pixels")

    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.manual_seed(63821)
    rng = np.random.default_rng(63821)
    context = uses_context(mode)
    width = 24
    model = RefinedIntrinsic(base.requires_grad_(False), base_edge, DetailHead(width))
    model = model.cuda().eval()

    print("Loading document-disjoint real pairs at detail resolution", flush=True)
    real, real_val, groups = training_data(args.archive, edge)
    print("Generating labeled crease and fold examples", flush=True)
    synthetic = corpus(288, edge, 426891, "cuda", family="hybrid")
    synthetic_val = corpus(64, edge, 429287, "cuda", family="hybrid")
    print("Precomputing frozen global light fields", flush=True)
    real, real_val, synthetic, synthetic_val = (
        cache_prior(model, dataset, context)
        for dataset in (real, real_val, synthetic, synthetic_val)
    )

    optimizer = torch.optim.AdamW(model.detail.parameters(), lr=7e-4, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=6e-5
    )
    scaler = torch.amp.GradScaler("cuda")
    best = float("inf")
    for step in range(1, args.steps + 1):
        model.detail.train()
        simulated = step % 2 == 1
        source = synthetic if simulated else real
        indices = rng.integers(len(source[0]), size=8)
        image, mask, gain, target, prior = subset(source, indices, rng)
        axes = tuple(axis for axis in (-2, -1) if rng.random() < 0.5)
        if axes:
            image, mask, gain, target, prior = (
                a.flip(axes) for a in (image, mask, gain, target, prior)
            )

        presented = with_context(image, mask, enabled=context)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            output = model.detail(presented, mask, prior)

        loss = training_objective(
            output,
            gain,
            image,
            target,
            mask,
            detail_weight=0.3 if simulated else 0,
            clean_weight=0.38,
        )
        if simulated:
            loss += 0.34 * masked_mean(
                (output - gain).abs(), detail_weights(gain, mask)
            )

        loss += 0.12 * masked_mean((output - prior).abs(), mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.detail.parameters(), 2.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()

        if step % 200 == 0 or step in (1, args.steps):
            held_real = validate(model, real_val, context, synthetic=False)
            held_synthetic = validate(model, synthetic_val, context, synthetic=True)
            criterion = 0.52 * held_real["cost"] + 0.48 * held_synthetic["cost"]
            record = {
                "step": step,
                "real": held_real,
                "synthetic": held_synthetic,
                "criterion": criterion,
            }
            print(json.dumps(record), flush=True)
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")

            if criterion < best:
                best = criterion
                temporary = args.output / "pending.pt"
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "mode": mode,
                        "edge": edge,
                        "width": int(checkpoint["width"]),
                        "detail_width": width,
                        "base_edge": base_edge,
                        "base_sha256": sha256(args.initial),
                        "groups": groups,
                        "selection": record,
                    },
                    temporary,
                )
                temporary.replace(args.output / "best.pt")


if __name__ == "__main__":
    main()
