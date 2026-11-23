"""Train v4 coordinate or gain fields on generated documents, CUDA only."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.io import write_json
from research.raw_v4_methods.models import CoordinateField, GainField
from research.raw_v4_methods.synthetic import (
    PROFILES,
    illuminate,
    procedural_page,
    residual,
    synthesize_geometry,
)


def dataset(task, count, seed):
    rng = np.random.default_rng(seed)
    images, masks, targets = [], [], []
    for index in range(count):
        reference = procedural_page(rng)
        profile = PROFILES[index % len(PROFILES)]
        delta = residual(rng, profile)
        warped = reference if task == "light" else synthesize_geometry(reference, delta)
        observed, gain = illuminate(rng, warped, profile)
        valid = np.ones(observed.shape[:2], np.float32)
        if rng.random() < 0.35:
            y, x = rng.integers([3, 3], list(np.array(valid.shape) - 14))
            valid[y : y + 12, x : x + 10] = 0
            observed[valid == 0] = 1

        images.append(np.rint(observed.transpose(2, 0, 1) * 255).astype(np.uint8))
        masks.append(valid[None].astype(np.uint8))
        targets.append(
            (delta if task == "geometry" else gain)
            .transpose(2, 0, 1)
            .astype(np.float16)
        )

    return tuple(
        torch.from_numpy(np.stack(items)).cuda() for items in (images, masks, targets)
    )


def batch_loss(model, task, batch):
    image, mask, target = (item.float() for item in batch)
    image = image / 255
    if task == "geometry":
        predicted = model(image)
        loss = F.smooth_l1_loss(predicted, target, beta=0.008)
        return loss, (predicted - target).square().sum(1).sqrt().mean()

    predicted = model(image, mask)
    difference = F.smooth_l1_loss(predicted, target, reduction="none", beta=0.1)
    loss = (difference * mask).sum() / (mask.sum() * 3)
    metric = ((predicted - target).abs() * mask).sum() / (mask.sum() * 3)
    return loss, metric


@torch.no_grad()
def validate(model, task, data):
    model.eval()
    total = 0.0
    for start in range(0, len(data[0]), 16):
        batch = tuple(x[start : start + 16] for x in data)
        _, metric = batch_loss(model, task, batch)
        total += float(metric) * len(batch[0])

    return total / len(data[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("geometry", "light"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-count", type=int, default=1000)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA; no CPU fallback")
    if min(args.steps, args.batch_size, args.train_count) < 1:
        parser.error("Counts must be positive")

    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(781)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = (CoordinateField() if args.task == "geometry" else GainField()).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, args.steps, eta_min=0.0001
    )
    print("prepare generated training and validation data", flush=True)
    training = dataset(args.task, args.train_count, 2381)
    validation = dataset(args.task, 160, 3491)
    start = perf_counter()
    initial = validate(model, args.task, validation)
    best, best_step = float("inf"), None
    history = [{"step": 0, "val": initial}]

    for step in range(1, args.steps + 1):
        model.train()
        indices = torch.randint(args.train_count, (args.batch_size,), device="cuda")
        batch = tuple(item[indices] for item in training)
        optim.zero_grad(set_to_none=True)
        loss, _ = batch_loss(model, args.task, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        schedule.step()
        if step % 100 == 0 or step == args.steps:
            score = validate(model, args.task, validation)
            history.append({"step": step, "val": score, "loss": float(loss.detach())})
            print(args.task, step, "val", round(score, 6), flush=True)
            if score < best:
                best, best_step = score, step
                torch.save(model.state_dict(), args.output / "best.pt")

    sources = [
        __file__,
        "research/raw_v4_methods/models.py",
        "research/raw_v4_methods/synthetic.py",
        "docs/raw-v4-methods-protocol.md",
    ]
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    write_json(
        args.output / "training.json",
        {
            "task": args.task,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(),
            "train_seed": 2381,
            "validation_seed": 3491,
            "initialization_seed": 781,
            "train_count": args.train_count,
            "validation_count": len(validation[0]),
            "batch_size": args.batch_size,
            "input_sha256": {str(path): digest(path) for path in sources},
            "history": history,
            "best_step": best_step,
            "best_val": best,
            "checkpoint_sha256": digest(args.output / "best.pt"),
            "seconds": perf_counter() - start,
        },
    )


if __name__ == "__main__":
    main()
