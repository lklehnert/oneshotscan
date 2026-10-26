"""Fit aspect model 2 using permitted Doc3D/UVDoc surface annotations."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from oneshotscan.aspect.model import (
    AspectConfig,
    AspectNet,
    FEATURE_COUNT,
    SCHEMA,
    aspect_features,
    sample_side,
)
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import load_rgb_manifest, safe_path


def prepare_meshes(manifest, split):
    payload = load_rgb_manifest(manifest)

    entries = [entry for entry in payload["samples"] if entry["split"] == split]
    meshes = []

    for entry in entries:
        path = safe_path(manifest.parent, entry["path"])

        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("An aspect supervision mesh has changed")

        with np.load(path, allow_pickle=False) as arrays:
            xyz = arrays["xyz"].astype(float)

        horizontal = np.diff(xyz, axis=1).mean(axis=(0, 1))
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.diff(xyz, axis=0).mean(axis=(0, 1))
        vertical -= horizontal * (vertical @ horizontal)
        vertical /= np.linalg.norm(vertical)
        normal = np.cross(horizontal, vertical)
        basis = np.stack((horizontal, vertical, normal), axis=1)
        meshes.append((xyz - xyz.mean(axis=(0, 1))) @ basis)

    if not meshes:
        raise ValueError("Aspect development needs nonempty geometry splits")

    return meshes, entries


def material_dimensions(xyz):
    width = np.median(np.linalg.norm(np.diff(xyz, axis=1), axis=-1).sum(axis=1))
    height = np.median(np.linalg.norm(np.diff(xyz, axis=0), axis=-1).sum(axis=0))
    return width, height


def augment_mesh(mesh, rng, *, profile="boundary"):
    """Scale a measured surface in its material axes and change virtual camera pose."""
    xyz = mesh.copy()
    requested_ratio = float(np.exp(rng.uniform(np.log(0.42), np.log(2.4))))
    width, height = material_dimensions(xyz)
    xyz[..., 0] *= requested_ratio / (width / height)
    width, height = material_dimensions(xyz)
    ratio = width / height
    angles = [*rng.uniform(-45, 45, 2), rng.uniform(-175, 175)]
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    camera = xyz @ rotation.T
    distance = np.max(np.ptp(camera, axis=(0, 1))) * rng.uniform(2.5, 5)
    camera += np.r_[rng.uniform(-0.15, 0.15, 2) * distance, distance]
    projected = camera[..., :2] / camera[..., 2:]
    corners = projected[[0, 0, -1, -1], [0, -1, -1, 0]]
    sides = [projected[0], projected[:, -1], projected[-1, ::-1], projected[::-1, 0]]
    start = int(np.argmin(corners.sum(axis=1)))
    sides = sides[start:] + sides[:start]
    samples = np.concatenate([sample_side(side) for side in sides])

    if start % 2:
        ratio = 1 / ratio

    return aspect_features(samples, np.eye(3), profile=profile), np.float32(
        np.log(ratio)
    )


def evaluate_aspect(model, features, labels):
    with torch.no_grad():
        tensor = torch.from_numpy(features).to(next(model.parameters()).device)
        prediction = model(tensor).cpu().numpy()

    error = np.abs(np.exp(prediction - labels) - 1)
    baseline = np.abs(np.exp(features[:, FEATURE_COUNT - 1] - labels) - 1)
    return {
        "samples": len(error),
        "median_relative_error": float(np.median(error)),
        "p95_relative_error": float(np.quantile(error, 0.95)),
        "planar_baseline_median_relative_error": float(np.median(baseline)),
        "planar_baseline_p95_relative_error": float(np.quantile(baseline, 0.95)),
        "scope": "held-out UVDoc surfaces with varied proportions and virtual cameras",
        "boundary_source": "projected labels; predicted-boundary integration remains separate",
    }


def train_aspect(
    manifest, output, *, steps=5000, seed=103, profile="boundary", width=96
):
    manifest, output = Path(manifest), Path(output)
    config = AspectConfig(profile=profile, width=width)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Aspect training requires a fresh output directory")

    if steps < 1 or not torch.cuda.is_available():
        raise ValueError("Aspect training requires a positive budget and CUDA")

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.6)
    training, training_entries = prepare_meshes(manifest, "train")
    validation, validation_entries = prepare_meshes(manifest, "validation")
    training_ids = {entry["geometry_id"] for entry in training_entries}
    validation_ids = {entry["geometry_id"] for entry in validation_entries}

    if training_ids & validation_ids:
        raise ValueError("Aspect training and validation geometries overlap")

    rng = np.random.default_rng(seed)
    samples = [
        augment_mesh(training[index % len(training)], rng, profile=profile)
        for index in range(24000)
    ]
    train_x, train_y = map(np.asarray, zip(*samples, strict=True))
    validation_rng = np.random.default_rng(seed + 1)
    samples = [
        augment_mesh(mesh, validation_rng, profile=profile)
        for mesh in validation
        for _ in range(16)
    ]
    val_x, val_y = map(np.asarray, zip(*samples, strict=True))
    model = AspectNet(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00005
    )
    train_x, train_y = (
        torch.from_numpy(train_x).cuda(),
        torch.from_numpy(train_y).cuda(),
    )
    metadata = {
        "schema": SCHEMA,
        "config": config.to_dict(),
        "source_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("aspect_model.py", "aspect_training.py")
        },
        "training_sources": sorted(
            {entry["source_dataset"] for entry in training_entries}
        ),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "train_geometries": sorted(training_ids),
        "validation_geometries": sorted(validation_ids),
        "seed": seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "augmentation": "material-axis scaling of permitted meshes and calibrated camera poses",
        "inference_inputs": "predicted RGB boundary and camera intrinsics",
        "metric_scale_observable": False,
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    best, best_step = float("inf"), 0
    started = time.perf_counter()

    for step in range(1, steps + 1):
        indices = torch.randint(len(train_x), (128,), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(train_x[indices]), train_y[indices], beta=0.1)

        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite aspect model loss")

        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 500 == 0 or step == steps:
            evaluation = evaluate_aspect(model, val_x, val_y)
            write_json(output / f"validation-{step}.json", evaluation)
            print(json.dumps({"step": step, **evaluation}), flush=True)

            if evaluation["p95_relative_error"] < best:
                best, best_step = evaluation["p95_relative_error"], step
                torch.save(
                    {
                        "schema": SCHEMA,
                        "config": config.to_dict(),
                        "state_dict": model.state_dict(),
                        "metadata": {**metadata, "step": step},
                    },
                    output / "best.pt",
                )

    result = {
        **metadata,
        "best_step": best_step,
        "best_validation_p95": best,
        "duration_seconds": time.perf_counter() - started,
    }
    write_json(output / "run.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument(
        "--profile", choices=("boundary", "projective"), default="boundary"
    )
    parser.add_argument("--width", type=int, default=96)
    arguments = parser.parse_args()
    print(json.dumps(train_aspect(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
