"""Train a photograph-conditioned cross-raster state-space geometry model."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.geometry.selective_scan import StateGeometry, StateGeometryConfig


SCHEMA = "oneshotscan-state-geometry-v1"


def digest(path):
    value = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)

    return value.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def configure_runtime(seed, device):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)


def training_target(photo, annotation_xy, xyz, grid_hw):
    """Annotations are accessed only while constructing supervised targets."""
    xy = np.asarray(annotation_xy)
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    xy = np.rot90(xy, origin).copy()
    width, height = material_dimensions(np.rot90(xyz, origin))

    if not np.isfinite(xy).all() or min(width, height) <= 0:
        raise ValueError(
            "Finite complete geometry and positive material sizes are required"
        )

    if not np.isfinite(width / height):
        raise ValueError("The material ratio is nonfinite")

    normalized = 2 * (xy + 0.5) / np.asarray(photo.shape[1::-1]) - 1
    grid = torch.from_numpy(normalized.astype(np.float32)).permute(2, 0, 1)[None]
    grid = F.interpolate(grid, size=grid_hw, mode="bilinear", align_corners=True)[0]
    return grid, float(np.log(width / height))


def geometry_loss(prediction, target_grid, target_aspect):
    delta = (prediction["grid"] - target_grid) * 320
    distances = torch.linalg.vector_norm(delta, dim=1)
    per_capture = distances.flatten(1)
    tail_count = max(1, math.ceil(per_capture.shape[1] * 0.1))
    # Batch dimensions agree; perimeter lengths concatenate along dimension one.
    edges = torch.cat(
        (
            distances[:, 0],
            distances[:, -1],
            distances[:, 1:-1, 0],
            distances[:, 1:-1, -1],
        ),
        dim=1,
    )
    differences = (
        torch.diff(delta, dim=-1).abs().mean() + torch.diff(delta, dim=-2).abs().mean()
    ) / 2
    terms = {
        "node": distances.mean(),
        "tail": per_capture.topk(tail_count, dim=1).values.mean(),
        "edge": edges.mean(),
        "differential": differences,
        "aspect": (prediction["log_aspect"] - target_aspect).abs().mean(),
    }
    loss = (
        terms["node"]
        + 0.5 * terms["tail"]
        + 0.5 * terms["edge"]
        + 0.5 * terms["differential"]
        + 20 * terms["aspect"]
    )
    return loss, terms, distances


def balanced_groups(entries):
    groups = {}

    for index, entry in enumerate(entries):
        groups.setdefault(entry["source_dataset"], []).append(index)

    if set(groups) != {"doc3d", "uvdoc-raw"}:
        raise ValueError("Training requires both permitted Doc3D and UVDoc sources")

    return list(groups.values())


def make_batch(pages, groups, generator, batch_size, image_edge, grid_hw, device):
    images, targets, aspects, identifiers = [], [], [], []

    for _ in range(batch_size):
        group = groups[int(generator.integers(len(groups)))]
        index = group[int(generator.integers(len(group)))]
        photo, _, xy = pages.composition(index, isotropic_augmentation=True)
        target, aspect = training_target(
            photo, xy, pages.samples[index]["xyz"], grid_hw
        )
        image = cv2.resize(
            photo, (image_edge, image_edge), interpolation=cv2.INTER_AREA
        )
        images.append(image)
        targets.append(target)
        aspects.append(aspect)
        identifiers.append(pages.entries[index]["id"])

    image = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device)
    target = torch.stack(targets).to(device)
    aspect = torch.tensor(aspects, dtype=torch.float32, device=device)
    return image, target, aspect, identifiers


def checkpoint_state(
    model, optimizer, identity, step, generator, pages, seen, compositions
):
    return {
        "schema": SCHEMA,
        "config": model.configuration(),
        "identity": identity,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "generator": generator.bit_generator.state,
        "composition_rng": pages.rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "seen_ids": sorted(seen),
        "compositions": compositions,
    }


def train(
    manifest,
    output,
    *,
    steps=25000,
    image_edge=640,
    batch_size=2,
    accumulation=2,
    width=256,
    depth=12,
    seed=6143,
    device="cuda",
    resume=False,
):
    configure_runtime(seed, device)
    manifest, output = Path(manifest).resolve(), Path(output)
    config = StateGeometryConfig(width=width, depth=depth)
    package = Path(__file__).resolve().parents[1]
    identity = {
        "schema": SCHEMA,
        "architecture": "independent four-raster selective diagonal-state mapper",
        "manifest_sha256": digest(manifest),
        "config": dict(config.__dict__),
        "training": {
            "steps": steps,
            "image_edge": image_edge,
            "batch_size": batch_size,
            "accumulation": accumulation,
            "seed": seed,
            "optimizer": "AdamW",
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "warmup_steps": 500,
            "tail_fraction": 0.1,
            "isotropic_augmentation": True,
        },
        "source_sha256": {
            str(path.relative_to(package)): digest(path)
            for path in sorted(package.rglob("*.py"))
        },
        "input_contract": "ordinary unmarked RGB photograph only",
        "initialization": "from scratch; no external or former model weights",
    }

    if min(steps, batch_size, accumulation) < 1 or image_edge < 32 or image_edge % 32:
        raise ValueError(
            "Positive training settings and a multiple-of-32 image edge are required"
        )

    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)

        if canonical(state["identity"]) != canonical(identity):
            raise ValueError(
                "Resume configuration, source or manifest identity changed"
            )

        if state["step"] >= steps:
            raise ValueError("This training trial is already complete")
    else:
        output.mkdir(parents=True, exist_ok=False)
        state = None
        save_json(output / "identity.json", identity)

    pages = RGBPages(manifest, "train", seed=seed)
    groups = balanced_groups(pages.entries)
    generator = np.random.default_rng(seed + 1)
    model = StateGeometry(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    start_step, seen, compositions = 0, set(), 0

    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        generator.bit_generator.state = state["generator"]
        pages.rng.bit_generator.state = state["composition_rng"]
        torch.set_rng_state(state["torch_rng"])

        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])

        start_step = state["step"]
        seen = set(state["seen_ids"])
        compositions = state["compositions"]

    model.train()
    started = time.monotonic()
    final_record = None

    for step in range(start_step + 1, steps + 1):
        warmup = min(step / 500, 1)
        progress = max(0, (step - 500) / max(steps - 500, 1))
        learning_rate = (
            0.0003 * warmup * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        )

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        record_terms = {}
        record_loss = 0.0
        batch_errors = []

        for _ in range(accumulation):
            image, target, aspect, identifiers = make_batch(
                pages, groups, generator, batch_size, image_edge, config.grid_hw, device
            )
            prediction = model(image)
            loss, terms, distances = geometry_loss(prediction, target, aspect)

            if not torch.isfinite(loss):
                raise FloatingPointError("The training objective became nonfinite")

            (loss / accumulation).backward()
            record_loss += float(loss.detach()) / accumulation
            batch_errors.append(distances.detach().flatten().cpu())
            seen.update(identifiers)
            compositions += len(identifiers)

            for name, value in terms.items():
                record_terms[name] = (
                    record_terms.get(name, 0.0) + float(value.detach()) / accumulation
                )

        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("Model gradients became nonfinite")

        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            errors = torch.cat(batch_errors)
            final_record = {
                "step": step,
                "loss": record_loss,
                "terms": record_terms,
                "learning_rate": learning_rate,
                "mapping_training_prepared640_px": {
                    "median": float(errors.median()),
                    "p95": float(torch.quantile(errors, 0.95)),
                },
                "seen_training_ids": len(seen),
                "compositions": compositions,
                "segment_wall_seconds": time.monotonic() - started,
            }
            print(json.dumps(final_record, allow_nan=False), flush=True)
            save_json(output / "progress.json", final_record)

        if step % 250 == 0 or step == steps:
            checkpoint_path = output / "last.pt"
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(
                checkpoint_state(
                    model,
                    optimizer,
                    identity,
                    step,
                    generator,
                    pages,
                    seen,
                    compositions,
                ),
                temporary,
            )
            os.replace(temporary, checkpoint_path)

    summary = {
        "identity": identity,
        "final": final_record,
        "completed_optimizer_steps": steps,
        "training_ids": sorted(seen),
        "unique_training_ids": len(seen),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": digest(output / "last.pt"),
        "resources": {
            "device": (
                torch.cuda.get_device_name()
                if str(device).startswith("cuda")
                else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(device).startswith("cuda")
                else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "segment_wall_seconds": time.monotonic() - started,
        },
        "scope": "training diagnostics only; full native evaluation required",
    }
    save_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--image-edge", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6143)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
