"""Bounded CUDA experiment with analytic camera augmentation and a fixed teacher."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from research.raw_v3_learning.data import TrainingCorpus
from research.raw_v3_learning.fine_tune import (
    evaluate,
    geometry_loss,
    save_checkpoint,
    trainable_parameters,
)
from research.raw_v3_robust.augmentation import augment


def source_hashes():
    paths = [
        Path(__file__),
        Path(__file__).with_name("augmentation.py"),
        Path("research/raw_v3_learning/data.py"),
        Path("research/raw_v3_learning/fine_tune.py"),
        Path("src/oneshotscan/geometry/rgb_grid.py"),
        Path("docs/raw-v3-robust-protocol.md"),
    ]
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA required; no CPU training fallback")

    if args.steps not in {4, 2000}:
        raise ValueError("Only separate four-update smoke or frozen 2000-update run")

    torch.set_num_threads(2)
    torch.manual_seed(20261115)
    torch.cuda.manual_seed_all(20261115)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    corpus = TrainingCorpus(args.data)
    predictor = RGBGridPredictor(args.checkpoint, device="cuda")
    model = predictor.model
    parameters = trainable_parameters(model, "full")
    teacher = RGBGridPredictor(args.checkpoint, device="cuda").model
    teacher.requires_grad_(False)
    teacher.eval()
    optimizer = torch.optim.AdamW(parameters, lr=5e-6, weight_decay=1e-4)
    interval = 500 if args.steps == 2000 else 4
    config = {
        "experiment": "perspective-teacher-v1",
        "steps": args.steps,
        "eval_every": interval,
        "batch_size": 4,
        "seed": 20261115,
        "learning_rate": 5e-6,
        "teacher_weight": 0.25,
        "weight_decay": 1e-4,
        "initial_checkpoint_sha256": predictor.checkpoint_sha256,
        "manifest_sha256": corpus.manifest_sha256,
        "selection_sha256": corpus.manifest["selection_sha256"],
        "source_hashes": source_hashes(),
        "scoring": "fixed native chart; no label-dependent orientation selection",
        "trainable_parameters": sum(x.numel() for x in parameters),
        "bn_statistics_frozen": True,
        "auxiliary_3d_head_frozen": True,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    output = Path(args.output)
    if args.resume:
        path = output / "last.pt"
        if torch.serialization.get_unsafe_globals_in_checkpoint(path):
            raise ValueError("Unexpected checkpoint globals")

        payload = torch.load(path, map_location="cuda", weights_only=True)
        if payload["config"] != config:
            raise ValueError("Resume source/config/data identity changed")

        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        torch.set_rng_state(payload["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in payload["cuda_rng"]])
        start, best = payload["step"], payload["best"]
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        result = evaluate(model, corpus, output, 0)
        start, best = 0, {
            "step": 0,
            "score": result["selection_mean_capture_median_px"],
        }
        save_checkpoint(output / "step-00000.pt", model, optimizer, 0, config, best)
        save_checkpoint(output / "last.pt", model, optimizer, 0, config, best)

    print(json.dumps(config), flush=True)
    clock = time.monotonic()
    with (output / "training.jsonl").open("a") as log:
        for step in range(start + 1, args.steps + 1):
            indices = torch.randint(len(corpus.train), (4,)).tolist()
            records = [corpus.train[index] for index in indices]
            images = torch.stack([corpus.rgb(record) for record in records]).cuda()
            targets = torch.stack([corpus.target(record) for record in records]).cuda()

            with torch.no_grad():
                initial_map, _ = teacher(images)

            images, targets, initial_map = augment(images, targets, initial_map)
            optimizer.zero_grad(set_to_none=True)
            prediction, _ = model(images)
            supervised = geometry_loss(prediction, targets)
            preservation = geometry_loss(prediction, initial_map)
            loss = supervised + 0.25 * preservation
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")

            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=10)
            if not torch.isfinite(norm):
                raise ValueError("Nonfinite gradient norm")

            optimizer.step()
            if step == 1 or step % 20 == 0:
                row = {
                    "step": step,
                    "supervised_px": float(supervised.detach()),
                    "preservation_px": float(preservation.detach()),
                    "elapsed_seconds": time.monotonic() - clock,
                    "peak_cuda_MiB": torch.cuda.max_memory_allocated() / 1024**2,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)

            if step % interval == 0 or step == args.steps:
                if source_hashes() != config["source_hashes"]:
                    raise ValueError("Frozen experiment sources changed during run")

                result = evaluate(model, corpus, output, step)
                score = result["selection_mean_capture_median_px"]
                if score < best["score"]:
                    best = {"step": step, "score": score}

                save_checkpoint(
                    output / f"step-{step:05d}.pt", model, optimizer, step, config, best
                )
                (output / "best-step.json").write_text(
                    json.dumps(best, indent=2) + "\n"
                )
                print(json.dumps({"development": result, "best": best}), flush=True)

            if step % 25 == 0 or step == args.steps:
                save_checkpoint(
                    output / "last.pt", model, optimizer, step, config, best
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default="artifacts/models/uvdoc.pkl")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
