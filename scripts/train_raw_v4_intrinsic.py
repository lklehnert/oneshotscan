"""Train a source-photo illumination field on procedural scenes, not test data."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research.raw_v4_methods.intrinsic_model import (
    IntrinsicNet,
    masked_mean,
    training_objective,
    with_context,
)
from research.raw_v4_methods.intrinsic_scenes import intrinsic_scene


def corpus(count, edge, seed, device, family="analytic", *, documents=None):
    photos = np.empty((count, 3, edge, edge), dtype=np.uint8)
    targets = np.empty_like(photos)
    masks = np.empty((count, 1, edge, edge), dtype=np.uint8)
    gains = np.empty(photos.shape, dtype=np.float16)
    document_rng = np.random.default_rng(seed)
    for index in range(count):
        use_family = (
            ("surface" if (index // 8) % 3 else "analytic")
            if family == "hybrid"
            else family
        )
        document = None
        if documents is not None:
            document = documents[document_rng.integers(len(documents))]
            document = np.rot90(document, int(document_rng.integers(4)))
            if document_rng.random() < 0.5:
                document = document[:, ::-1]

        photo, mask, gain, target, _ = intrinsic_scene(
            index, edge=edge, seed=seed, family=use_family, document=document
        )
        photos[index] = np.uint8(np.rint(photo.transpose(2, 0, 1) * 255))
        targets[index] = np.uint8(np.rint(target.transpose(2, 0, 1) * 255))
        masks[index, 0] = mask
        gains[index] = gain.transpose(2, 0, 1)

    return tuple(
        torch.from_numpy(a).to(device) for a in (photos, masks, gains, targets)
    )


def batch(dataset, ids):
    photo, paper, gain, target = (a[ids].float() for a in dataset)
    return photo / 255, paper, gain, target / 255


@torch.inference_mode()
def validate(model, data, context, batch_size, *, detail_weight=0, clean_weight=0.17):
    model.eval()
    logs, clean, losses = [], [], []
    for start in range(0, len(data[0]), batch_size):
        photo, mask, gain, target = batch(data, slice(start, start + batch_size))
        with torch.autocast("cuda", enabled=photo.is_cuda):
            output = model(with_context(photo, mask, enabled=context), mask)

        output = output.float()
        logs.append(float(masked_mean((output - gain).abs(), mask)))
        clean.append(
            float(
                masked_mean(output, mask * (gain.max(dim=1, keepdim=True).values == 0))
            )
        )
        objective = training_objective(
            output,
            gain,
            photo,
            target,
            mask,
            detail_weight=detail_weight,
            clean_weight=clean_weight,
        )
        losses.append(float(objective))

    return {
        "loss": float(np.mean(losses)),
        "log_mae": float(np.mean(logs)),
        "untouched_gain": float(np.mean(clean)),
    }


def train(args, training, validation, mode):
    context = mode == "context"
    arm = args.output / mode
    arm.mkdir(exist_ok=False)
    torch.manual_seed(args.seed)
    schedule_rng = torch.Generator(device=args.device).manual_seed(args.seed)
    model = IntrinsicNet(args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=args.lr / 8
    )
    cuda = args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    best = float("inf")
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        model.train()
        ids = torch.randint(
            len(training[0]), (args.batch,), generator=schedule_rng, device=args.device
        )
        photo, mask, gain, target = batch(training, ids)
        presented = with_context(photo, mask, enabled=context)
        if context and step % 5 == 0:
            presented = with_context(photo, mask, enabled=False)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=cuda):
            output = model(presented, mask)

        loss = training_objective(
            output.float(), gain, photo, target, mask, detail_weight=args.detail_weight
        )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step == 1 or step % args.validate_every == 0 or step == args.steps:
            valid = validate(
                model, validation, context, args.batch, detail_weight=args.detail_weight
            )
            record = {
                "step": step,
                "mode": mode,
                "training_loss": float(loss.detach()),
                "elapsed_seconds": time.monotonic() - started,
                "validation": valid,
            }
            print(json.dumps(record, sort_keys=True), flush=True)
            with (arm / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

            if valid["loss"] < best:
                best = valid["loss"]
                checkpoint = {
                    "weights": model.state_dict(),
                    "width": args.width,
                    "edge": args.edge,
                    "mode": mode,
                    "step": step,
                    "train_seed": args.seed,
                    "validation_seed": args.validation_seed,
                    "scene_family": args.family,
                    "validation": valid,
                }
                temporary = arm / "candidate.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(arm / "best.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--family", choices=("analytic", "surface", "hybrid"), default="analytic"
    )
    parser.add_argument("--mode", choices=("context", "masked", "both"), default="both")
    parser.add_argument("--train", type=int, default=1536)
    parser.add_argument("--validation", type=int, default=144)
    parser.add_argument("--seed", type=int, default=75611)
    parser.add_argument("--validation-seed", type=int, default=61019)
    parser.add_argument("--edge", type=int, default=192)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--detail-weight", type=float, choices=(0, 0.2), default=0)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    if args.edge < 64 or args.edge % 16 or args.width % 4:
        parser.error("Use edge >=64 divisible by 16, and width divisible by 4")

    if args.seed == args.validation_seed:
        parser.error("Training and validation seeds must differ")

    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = True

    print(
        f"Building {args.train} training and {args.validation} validation scenes",
        flush=True,
    )
    training = corpus(args.train, args.edge, args.seed, args.device, args.family)
    validation = corpus(
        args.validation, args.edge, args.validation_seed, args.device, args.family
    )
    (args.output / "config.json").write_text(
        json.dumps(
            {**vars(args), "output": str(args.output), "torch": torch.__version__},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for mode in ("context", "masked") if args.mode == "both" else (args.mode,):
        train(args, training, validation, mode)


if __name__ == "__main__":
    main()
