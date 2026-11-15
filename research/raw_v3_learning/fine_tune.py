"""Reproducible geometry-only UVDoc fine-tuning on validated CUDA hardware."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from oneshotscan.pipeline.raw_scan import check_grid
from research.raw_v3_learning.data import INPUT_HW, TrainingCorpus, augment


def trainable_parameters(model, mode):
    for name, parameter in model.named_parameters():
        enabled = (
            name.startswith("out_point_positions2D.")
            if mode == "head"
            else not name.startswith("out_point_positions3D.")
        )
        parameter.requires_grad_(enabled)
    # Evaluation mode freezes BN running statistics, not autograd/affine weights.
    model.eval()
    return [x for x in model.parameters() if x.requires_grad]


def geometry_loss(predicted, target):
    scale = predicted.new_tensor([487, 711])[None, :, None, None] / 2
    predicted, target = predicted * scale, target * scale
    coordinates = F.smooth_l1_loss(predicted, target, beta=1.0)
    derivatives = (
        sum(
            (torch.diff(predicted, dim=axis) - torch.diff(target, dim=axis))
            .abs()
            .mean()
            for axis in (-2, -1)
        )
        / 2
    )
    return coordinates + 0.1 * derivatives


def fixed_chart_errors(predicted, target):
    """Score the declared native chart as-is: NO target-driven gauge choice."""
    penalty = float(np.hypot(*INPUT_HW))
    failure = None
    try:
        check_grid(predicted)
        error = np.linalg.norm(predicted - target, axis=-1)
        outside = ((predicted < 0) | (predicted > [487, 711])).any(axis=-1)
        error[outside] = penalty
    except ValueError as exc:
        failure = str(exc)
        error = np.full((45, 31), penalty)
    return error, failure


def evaluate(model, corpus, output, step):
    """Persist ALL predictions first, then open development reference labels."""
    directory = output / f"development-{step:05d}"
    directory.mkdir(exist_ok=False)
    predictions = []
    with torch.inference_mode():
        for record in corpus.development:
            grid, _ = model(corpus.rgb(record)[None].cuda())
            predictions.append(grid[0].cpu().numpy().transpose(1, 2, 0))
    ids = np.asarray([x["id"] for x in corpus.development])
    np.savez_compressed(
        directory / "predictions.npz", ids=ids, normalized_xy=np.stack(predictions)
    )
    errors, records = [], []
    scale = np.array([487, 711], dtype=float) / 2
    for record, prediction in zip(corpus.development, predictions, strict=True):
        predicted = (prediction.astype(float) + 1) * scale
        target = (
            corpus.target(record).numpy().transpose(1, 2, 0).astype(float) + 1
        ) * scale
        error, failure = fixed_chart_errors(predicted, target)
        errors.append(error)
        records.append(
            {
                "id": record["id"],
                "median_px": float(np.median(error)),
                "failure": failure,
            }
        )
    values = np.stack(errors)
    result = {
        "step": step,
        "median_px": float(np.median(values)),
        "p95_px": float(np.quantile(values, 0.95)),
        "selection_mean_capture_median_px": float(
            np.mean(np.median(values, axis=(1, 2)))
        ),
        "rejected": sum(x["failure"] is not None for x in records),
        "per_sample": records,
        "chart": "Fixed native material chart; no per-capture gauge matching",
        "warning": "Additional-training development split; overlaps original pretraining. Not independent generalization or the historical C4 metric.",
    }
    np.savez_compressed(directory / "errors.npz", ids=ids, errors=values)
    (directory / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def save_checkpoint(path, model, optimizer, step, config, best):
    temporary = path.with_suffix(".part")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "config": config,
            "best": best,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        },
        temporary,
    )
    temporary.replace(path)


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Actual CUDA execution required; no CPU fallback")
    if (
        not 1 <= args.steps <= 20000
        or not 1 <= args.batch_size <= 16
        or args.eval_every < 1
    ):
        raise ValueError("Invalid bounded training schedule")
    torch.set_num_threads(2)
    torch.manual_seed(20261115)
    torch.cuda.manual_seed_all(20261115)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    corpus = TrainingCorpus(args.data)
    predictor = RGBGridPredictor(args.checkpoint, device="cuda")
    model = predictor.model
    parameters = trainable_parameters(model, args.mode)
    learning_rate = 1e-4 if args.mode == "head" else 1e-5
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
    config = {
        "mode": args.mode,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_every": args.eval_every,
        "seed": 20261115,
        "learning_rate": learning_rate,
        "loss": "source-pixel SmoothL1(beta1) + .1 first-derivative L1",
        "scoring": "fixed native chart; no label-dependent orientation selection",
        "initial_checkpoint_sha256": predictor.checkpoint_sha256,
        "manifest_sha256": corpus.manifest_sha256,
        "selection_sha256": corpus.manifest["selection_sha256"],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_source_sha256": hashlib.sha256(
            Path(__file__).with_name("data.py").read_bytes()
        ).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "trainable_parameters": sum(x.numel() for x in parameters),
        "bn_statistics_frozen": True,
        "auxiliary_3d_head_frozen": True,
    }
    output = Path(args.output)
    if args.resume:
        payload = torch.load(output / "last.pt", map_location="cuda", weights_only=True)
        if payload["config"] != config:
            raise ValueError("Resume config/data/source identity changed")
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in payload["cuda_rng"]])
        start, best = payload["step"], payload["best"]
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        initial = evaluate(model, corpus, output, 0)
        start, best = 0, {
            "step": 0,
            "score": initial["selection_mean_capture_median_px"],
        }
        save_checkpoint(output / "step-00000.pt", model, optimizer, 0, config, best)
        save_checkpoint(output / "last.pt", model, optimizer, 0, config, best)
    print(json.dumps(config), flush=True)
    clock = time.monotonic()
    with (output / "training.jsonl").open("a") as log:
        for step in range(start + 1, args.steps + 1):
            indices = torch.randint(len(corpus.train), (args.batch_size,)).tolist()
            batch = [corpus.train[i] for i in indices]
            images = torch.stack([corpus.rgb(x) for x in batch]).cuda()
            target = torch.stack([corpus.target(x) for x in batch]).cuda()
            images, target = augment(images, target)
            optimizer.zero_grad(set_to_none=True)
            predicted, _ = model(images)
            loss = geometry_loss(predicted, target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite geometry training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=10)
            optimizer.step()
            if step % 20 == 0 or step == 1:
                row = {
                    "step": step,
                    "loss_source_px": float(loss.detach()),
                    "elapsed_seconds": time.monotonic() - clock,
                    "max_cuda_allocated_MiB": torch.cuda.max_memory_allocated()
                    / 1024**2,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                result = evaluate(model, corpus, output, step)
                score = result["selection_mean_capture_median_px"]
                if score < best["score"]:
                    best = {"step": step, "score": score}
                save_checkpoint(
                    output / f"step-{step:05d}.pt", model, optimizer, step, config, best
                )
                save_checkpoint(
                    output / "last.pt", model, optimizer, step, config, best
                )
                (output / "best-step.json").write_text(
                    json.dumps(best, indent=2) + "\n"
                )
                print(
                    json.dumps({k: v for k, v in result.items() if k != "per_sample"}),
                    flush=True,
                )
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="/mnt/zentrale-storage/ciptmp/raw-v3-uvdoc-576"
    )
    parser.add_argument("--checkpoint", default="artifacts/models/uvdoc.pkl")
    parser.add_argument("--mode", choices=["head", "full"], required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    print(json.dumps(train(parser.parse_args()), indent=2))
