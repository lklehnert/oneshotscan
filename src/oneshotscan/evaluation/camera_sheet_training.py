"""Supervised RGB-to-3D-sheet/camera training and fixed training controls."""

import argparse
from collections import Counter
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

from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest
from oneshotscan.geometry.camera_sheet import canonical_sheet, image_coordinates
from oneshotscan.geometry.camera_sheet_model import (
    CAMERA_SHEET_SCHEMA,
    CameraSheetConfig,
    CameraSheetNet,
    surface_aspect,
)


EXPANDED_MANIFEST_SHA256 = (
    "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def write_json(path, value):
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


def prepare_target(photo_hw, xy, xyz, grid_hw):
    """Annotations define training-only material axes and the 3D body frame."""
    xy, xyz = np.asarray(xy), np.asarray(xyz)
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    turn = int(np.argmin(corners.sum(axis=-1)))

    def resized(values):
        values = np.rot90(values, turn).copy().astype(np.float32)
        tensor = torch.from_numpy(values).permute(2, 0, 1)[None]
        result = F.interpolate(
            tensor, size=grid_hw, mode="bilinear", align_corners=True
        )
        return result[0].permute(1, 2, 0).numpy()

    xy = resized(xy)
    frame = canonical_sheet(resized(xyz))
    grid = image_coordinates(xy, photo_hw)
    sheet = torch.from_numpy(frame.points.astype(np.float32)).permute(2, 0, 1)
    normalized = torch.from_numpy(grid.astype(np.float32)).permute(2, 0, 1)
    aspect = float(surface_aspect(sheet[None])[0].log())
    return normalized, sheet, aspect


def metric_tensor(sheet):
    across = torch.diff(sheet, dim=-1) * (sheet.shape[-1] - 1)
    down = torch.diff(sheet, dim=-2) * (sheet.shape[-2] - 1)
    across = (across[:, :, 1:] + across[:, :, :-1]) / 2
    down = (down[:, :, :, 1:] + down[:, :, :, :-1]) / 2
    return torch.stack(
        (across.square().sum(1), down.square().sum(1), (across * down).sum(1)),
        dim=1,
    )


def camera_sheet_loss(prediction, target_grid, target_sheet, target_aspect):
    differences = (prediction["grid"] - target_grid) * 320
    distances = torch.linalg.vector_norm(differences, dim=1)
    flattened = distances.flatten(1)
    tail_count = max(1, math.ceil(flattened.shape[1] * 0.1))
    edges = torch.cat(
        (
            distances[:, 0],
            distances[:, -1],
            distances[:, 1:-1, 0],
            distances[:, 1:-1, -1],
        ),
        dim=1,
    )
    terms = {
        "reprojection": distances.mean(),
        "reprojection_tail": flattened.topk(tail_count, dim=1).values.mean(),
        "edge": edges.mean(),
        "sheet_3d": torch.linalg.vector_norm(
            prediction["sheet"] - target_sheet, dim=1
        ).mean(),
        "intrinsic_metric": (
            metric_tensor(prediction["sheet"]) - metric_tensor(target_sheet)
        )
        .abs()
        .mean(),
        "aspect": (prediction["log_aspect"] - target_aspect).abs().mean(),
        "camera_depth": F.relu(0.1 - prediction["depth"]).square().mean(),
    }
    loss = (
        terms["reprojection"]
        + 0.5 * terms["reprojection_tail"]
        + 0.5 * terms["edge"]
        + 160 * terms["sheet_3d"]
        + 20 * terms["intrinsic_metric"]
        + 20 * terms["aspect"]
        + 1000 * terms["camera_depth"]
    )
    return loss, terms, distances


def control_manifest(manifest, destination, seed):
    if destination.parent.resolve() != manifest.parent.resolve():
        raise ValueError("A subset manifest must retain the verified dataset root")

    if destination.exists():
        raise FileExistsError("Inspect an existing subset before reusing it")

    payload = load_rgb_manifest(manifest)
    generator = np.random.default_rng(seed)
    selected = []

    for source in ("doc3d", "uvdoc-raw"):
        entries = [
            entry
            for entry in payload["samples"]
            if entry["split"] == "train" and entry["source_dataset"] == source
        ]

        if len(entries) < 4:
            raise ValueError("Four training captures from each source are required")

        chosen = generator.choice(len(entries), 4, replace=False)
        selected.extend(entries[index] for index in chosen)

    validation_ids = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }

    if {entry["id"] for entry in selected} & validation_ids:
        raise ValueError("The fixed training control overlaps development captures")

    subset = dict(payload)
    subset["samples"] = selected
    subset["textures"] = [
        entry for entry in payload["textures"] if entry["split"] == "train"
    ]
    write_json(destination, subset)
    return destination


def source_groups(entries):
    groups = [
        [
            index
            for index, entry in enumerate(entries)
            if entry["source_dataset"] == source
        ]
        for source in ("doc3d", "uvdoc-raw")
    ]

    if not all(groups) or sum(map(len, groups)) != len(entries):
        raise ValueError("Training requires only Doc3D and UVDoc, both represented")

    return groups


def training_sample(pages, index, image_edge, grid_hw):
    photo, _, xy = pages.composition(index, isotropic_augmentation=True)
    target = prepare_target(photo.shape[:2], xy, pages.samples[index]["xyz"], grid_hw)
    image = cv2.resize(photo, (image_edge, image_edge), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).permute(2, 0, 1), *target, pages.entries[index]["id"]


def collect_batch(samples, device):
    images, grids, sheets, aspects, identifiers = zip(*samples, strict=True)
    return (
        torch.stack(images).to(device),
        torch.stack(grids).to(device),
        torch.stack(sheets).to(device),
        torch.tensor(aspects, dtype=torch.float32, device=device),
        list(identifiers),
    )


def checkpoint_state(
    model, optimizer, identity, step, generator, pages, seen, compositions
):
    return {
        "schema": CAMERA_SHEET_SCHEMA,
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
    encoder_width=32,
    latent_width=768,
    decoder_width=128,
    fixed_eight=False,
    learning_rate=0.0003,
    seed=7193,
    device="cuda",
    resume=False,
):
    manifest, output = Path(manifest), Path(output)

    if digest(manifest) != EXPANDED_MANIFEST_SHA256:
        raise ValueError("The verified expanded Doc3D/UVDoc manifest is required")

    if min(steps, batch_size, accumulation) < 1 or not 0 < learning_rate <= 0.01:
        raise ValueError(
            "Positive training settings and a bounded learning rate are required"
        )

    if fixed_eight and batch_size * accumulation != 8:
        raise ValueError(
            "The fixed control uses all eight captures per optimizer update"
        )

    config = CameraSheetConfig(
        image_edge=image_edge,
        encoder_width=encoder_width,
        latent_width=latent_width,
        decoder_width=decoder_width,
    )
    configure_runtime(seed, device)
    package = Path(__file__).parents[1]
    identity = {
        "schema": CAMERA_SHEET_SCHEMA,
        "manifest_sha256": digest(manifest),
        "config": config.__dict__,
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "accumulation": accumulation,
            "fixed_eight": fixed_eight,
            "learning_rate": learning_rate,
            "seed": seed,
            "image_edge": image_edge,
        },
        "source_sha256": {
            str(path.relative_to(package)): digest(path)
            for path in sorted(package.rglob("*.py"))
        },
        "input_contract": "ordinary unmarked RGB photograph only",
        "initialization": "from scratch; no former model or external pretrained weights",
        "geometry": "inferred 3D sheet projected through an RGB-inferred central camera",
    }
    subset = (
        manifest.parent / f"{output.name}-manifest.json" if fixed_eight else manifest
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
        write_json(output / "identity.json", identity)

        if fixed_eight:
            control_manifest(manifest, subset, seed)

    pages = RGBPages(subset, "train", seed=seed)
    groups = source_groups(pages.entries)
    counts = Counter(entry["source_dataset"] for entry in pages.entries)
    expected = (
        {"doc3d": 4, "uvdoc-raw": 4}
        if fixed_eight
        else {"doc3d": 1337, "uvdoc-raw": 774}
    )

    if counts != expected:
        raise ValueError("The selected training corpus does not match its protocol")

    generator = np.random.default_rng(seed + 1)
    fixed = (
        [
            training_sample(pages, index, image_edge, config.grid_hw)
            for index in range(8)
        ]
        if fixed_eight
        else None
    )
    model = CameraSheetNet(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01
    )
    start_step, seen, compositions = 0, set(), 0

    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        generator.bit_generator.state = state["generator"]
        pages.rng.bit_generator.state = state["composition_rng"]
        torch.set_rng_state(state["torch_rng"])

        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])

        start_step, seen = state["step"], set(state["seen_ids"])
        compositions = state["compositions"]

    started = time.monotonic()
    model.train()
    final = None

    for step in range(start_step + 1, steps + 1):
        warmup = min(step / (50 if fixed_eight else 500), 1)
        progress = (step - 1) / max(steps - 1, 1)
        cosine = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        current_rate = learning_rate * warmup * cosine

        for group in optimizer.param_groups:
            group["lr"] = current_rate

        optimizer.zero_grad(set_to_none=True)
        losses, terms_sum, errors = [], {}, []
        fixed_order = generator.permutation(8) if fixed_eight else None

        for microbatch in range(accumulation):
            samples = []

            for position in range(batch_size):
                if fixed_eight:
                    index = fixed_order[microbatch * batch_size + position]
                    sample = fixed[index]
                else:
                    group = groups[int(generator.integers(len(groups)))]
                    index = group[int(generator.integers(len(group)))]
                    sample = training_sample(pages, index, image_edge, config.grid_hw)

                samples.append(sample)

            batch = collect_batch(samples, device)
            image, target_grid, target_sheet, target_aspect, identifiers = batch
            prediction = model(image)
            loss, terms, distances = camera_sheet_loss(
                prediction, target_grid, target_sheet, target_aspect
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("The camera-sheet objective became nonfinite")

            (loss / accumulation).backward()
            losses.append(float(loss.detach()))
            errors.append(distances.detach().flatten())
            seen.update(identifiers)
            compositions += len(identifiers)

            for key, value in terms.items():
                terms_sum[key] = (
                    terms_sum.get(key, 0) + float(value.detach()) / accumulation
                )

        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("The camera-sheet gradients became nonfinite")

        optimizer.step()

        if step == 1 or step % 100 == 0 or step == steps:
            measured = torch.cat(errors)
            final = {
                "step": step,
                "loss": float(np.mean(losses)),
                "terms": terms_sum,
                "mapping_training_prepared640_px": {
                    "median": float(measured.median()),
                    "p95": float(torch.quantile(measured, 0.95)),
                    "maximum": float(measured.max()),
                },
                "learning_rate": current_rate,
                "seen_training_ids": len(seen),
                "compositions": compositions,
                "segment_wall_seconds": time.monotonic() - started,
            }
            print(json.dumps(final), flush=True)
            write_json(output / "progress.json", final)

        if step % 250 == 0 or step == steps:
            state = checkpoint_state(
                model, optimizer, identity, step, generator, pages, seen, compositions
            )
            torch.save(state, output / "last.pt.tmp")
            os.replace(output / "last.pt.tmp", output / "last.pt")

    summary = {
        "identity": identity,
        "final": final,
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
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--image-edge", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--encoder-width", type=int, default=32)
    parser.add_argument("--latent-width", type=int, default=768)
    parser.add_argument("--decoder-width", type=int, default=128)
    parser.add_argument("--fixed-eight", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=7193)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
