"""Train the fresh RGB normal/camera estimator only on checked Doc3D and UVDoc."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch

from oneshotscan.data.capture_rgb import CaptureRGBPages
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest
from oneshotscan.geometry.normal_estimator import NormalCameraNet, normal_prediction_loss
from oneshotscan.geometry.normal_estimator_data import (
    normal_training_batch,
    prepare_normal_targets,
)


MANIFEST_SHA256 = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"


def training_identity(manifest, *, steps, batch_size, input_size, seed):
    manifest = Path(manifest)
    payload = load_rgb_manifest(manifest)
    training = [entry for entry in payload["samples"] if entry["split"] == "train"]
    validation = [entry for entry in payload["samples"] if entry["split"] == "validation"]
    counts = Counter(entry["source_dataset"] for entry in training)

    if (
        file_hash(manifest) != MANIFEST_SHA256
        or counts != {"doc3d": 1337, "uvdoc-raw": 774}
        or len(validation) != 126
        or {entry["id"] for entry in training} & {entry["id"] for entry in validation}
        or not isinstance(steps, int)
        or steps < 1
        or not isinstance(batch_size, int)
        or batch_size < 1
        or not isinstance(input_size, int)
        or input_size < 32
    ):
        raise ValueError("Normal training requires the fixed checked corpus and valid settings")

    source_root = Path(__file__).resolve().parents[1]
    source_paths = [
        Path(__file__),
        source_root / "geometry/normal_estimator.py",
        source_root / "geometry/normal_estimator_data.py",
        source_root / "geometry/normal_surface.py",
        source_root / "data/capture_rgb.py",
        source_root / "data/rgb_data.py",
    ]
    settings = {
        "method": "camera-frame RGB normals with inferred pinhole parameters",
        "architecture": "NormalCameraNet-v1",
        "manifest_sha256": file_hash(manifest),
        "training_count": len(training),
        "training_sources": dict(counts),
        "validation_count": len(validation),
        "steps": steps,
        "batch_size": batch_size,
        "input_size": input_size,
        "seed": seed,
        "source_hashes": {
            str(path.relative_to(source_root)): file_hash(path) for path in source_paths
        },
        "objective": "normal cosine + 0.5 camera Huber + 0.2 foreground BCE",
        "checkpoint_selection": "predeclared final step; no development-score selection",
        "optimizer": "AdamW, 0.0003 peak learning rate, 0.0001 weight decay",
        "geometry_supervision": "XYZ-derived normals and fitted cameras; training only",
        "inference_input": "one ordinary unmarked RGB photograph only",
    }
    encoded = json.dumps(settings, sort_keys=True).encode()
    return settings, hashlib.sha256(encoded).hexdigest()


def save_training_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train(manifest, native_rgb_root, output, *, steps=25000, batch_size=4,
          input_size=640, seed=6101, device="cuda", resume=False):
    manifest, output = Path(manifest), Path(output)
    settings, identity = training_identity(
        manifest, steps=steps, batch_size=batch_size, input_size=input_size, seed=seed
    )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The new normal-model trial requires a CUDA runtime")

    if output.exists() and not resume:
        raise FileExistsError("New normal-model training requires a fresh output")

    if resume and not (output / "last.pt").is_file():
        raise FileNotFoundError("Resume requires a verified existing last checkpoint")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    torch.set_num_threads(4)
    pages = CaptureRGBPages(manifest, "train", native_rgb_root, seed=seed + 1)
    target_cache = prepare_normal_targets(pages)
    model = NormalCameraNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    first_step = 0
    seen_ids = set()
    history = []
    previous_wall_seconds = 0.0

    if resume:
        checkpoint = torch.load(output / "last.pt", map_location=device, weights_only=False)

        if checkpoint["identity"] != identity:
            raise ValueError("Resume checkpoint has a different physical-model identity")

        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        generator.bit_generator.state = checkpoint["generator_state"]
        pages.rng.bit_generator.state = checkpoint["composition_generator_state"]
        torch.set_rng_state(checkpoint["torch_generator_state"].cpu())

        if device == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_generator_state"])

        first_step = checkpoint["step"]
        seen_ids = set(checkpoint["seen_training_ids"])
        history = checkpoint["history"]
        previous_wall_seconds = checkpoint["training_wall_seconds"]

    else:
        output.mkdir(parents=True)
        write_json(output / "settings.json", {"identity": identity, **settings})
        write_json(output / "training-camera-labels.json", target_cache.camera_diagnostics)

    if first_step >= steps:
        raise ValueError("The verified checkpoint already completed this trial")

    started = time.monotonic()
    model.train()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def checkpoint_payload(step):
        return {
            "identity": identity,
            "settings": settings,
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "generator_state": generator.bit_generator.state,
            "composition_generator_state": pages.rng.bit_generator.state,
            "torch_generator_state": torch.get_rng_state(),
            "cuda_generator_state": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            "seen_training_ids": sorted(seen_ids),
            "history": history,
            "training_wall_seconds": previous_wall_seconds + time.monotonic() - started,
        }

    for step in range(first_step + 1, steps + 1):
        indices = generator.integers(0, len(pages), size=batch_size).tolist()
        photo, targets, identifiers = normal_training_batch(
            pages, target_cache, indices, input_size=input_size
        )
        photo = photo.to(device)
        targets = {name: tensor.to(device) for name, tensor in targets.items()}
        seen_ids.update(identifiers)
        warmup = min(1.0, step / 500)
        progress = min(1.0, max(0.0, (step - 500) / max(1, steps - 500)))
        learning_rate = warmup * (3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * progress)))

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            prediction = model(photo)
            loss, components = normal_prediction_loss(prediction, targets)

        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite new-model loss at step {step}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % 100 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "learning_rate": learning_rate,
                **{name: float(value) for name, value in components.items()},
            }
            history.append(record)
            print(json.dumps(record), flush=True)

        if step % 500 == 0 or step == steps:
            save_training_checkpoint(output / "last.pt", checkpoint_payload(step))

    save_training_checkpoint(output / "final.pt", checkpoint_payload(steps))
    summary = {
        "identity": identity,
        **settings,
        "completed_steps": steps,
        "unique_training_ids": len(seen_ids),
        "seen_training_ids": sorted(seen_ids),
        "compositions_seen": steps * batch_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "final_checkpoint_sha256": file_hash(output / "final.pt"),
        "history": history,
        "resources": {
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "training_wall_seconds": previous_wall_seconds + time.monotonic() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        },
        "qualifies_rgb_only_accuracy": False,
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--native-rgb-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=6101)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = train(**vars(args))
    print("SUMMARY", args.output / "summary.json")
    print("FINAL_CHECKPOINT_SHA256", result["final_checkpoint_sha256"])


if __name__ == "__main__":
    main()
