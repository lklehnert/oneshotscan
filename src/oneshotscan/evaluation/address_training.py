"""Reproducible RGB-only categorical source-address experiments."""

import argparse
from dataclasses import asdict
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

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.rgb_data import RGBPages, load_rgb_manifest
from oneshotscan.geometry.radix_address import (
    AddressConfig,
    SourceAddressModel,
    address_loss,
    save_address_model,
)
from oneshotscan.geometry.resample import bilinear_samples


SCHEMA = "oneshotscan-source-address-training-v1"


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def targets_for_composition(xy, xyz, image_hw, grid_hw):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    canonical = np.rot90(xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    v, u = np.meshgrid(
        np.linspace(0, canonical.shape[0] - 1, grid_hw[0]),
        np.linspace(0, canonical.shape[1] - 1, grid_hw[1]),
        indexing="ij",
    )
    sampled, valid = bilinear_samples(canonical, np.stack((u, v), axis=-1))

    if not valid.all() or not np.isfinite(sampled).all():
        raise ValueError("The complete source-address target must be supported")

    unit = (sampled + 0.5) / np.asarray(image_hw[::-1])
    return unit.astype(np.float32), float(np.log(width / height))


def choose_eight(entries):
    selected = []

    for source in ("doc3d", "uvdoc-raw"):
        candidates = sorted(
            (entry for entry in entries if entry["source_dataset"] == source),
            key=lambda entry: entry["id"],
        )

        if len({entry["id"] for entry in candidates}) < 4:
            raise ValueError("The capacity control needs four captures per source")

        selected.extend(entry["id"] for entry in candidates[:4])

    return selected


def prepare_fixed(manifest, output, seed=5219):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pages = RGBPages(manifest, "train", seed=seed)
    selected = choose_eight(pages.entries)
    records = {entry["id"]: index for index, entry in enumerate(pages.entries)}
    images, coordinates, surfaces = [], [], []

    for capture_id in selected:
        index = records[capture_id]
        image, _, xy = pages.composition(index)
        images.append(image)
        coordinates.append(xy)
        surfaces.append(pages.samples[index]["xyz"])

    path = output / "fixed-compositions.npz"
    # Source meshes can have different node counts. Save each mesh separately.
    arrays = {"images": np.stack(images), "ids": np.asarray(selected)}

    for index, (xy, xyz) in enumerate(zip(coordinates, surfaces)):
        arrays[f"xy_{index}"] = xy
        arrays[f"xyz_{index}"] = xyz

    np.savez_compressed(path, **arrays)
    write_json(
        output / "provenance.json",
        {
            "schema": SCHEMA,
            "scope": "eight frozen training compositions; no development accuracy",
            "manifest": str(Path(manifest).resolve()),
            "manifest_sha256": file_hash(manifest),
            "seed": seed,
            "ids": selected,
            "captures_per_source": 4,
            "selection_unit": "distinct capture IDs, not distinct geometry groups",
            "data_sha256": file_hash(path),
        },
    )
    return path


def fixed_arrays(path, config):
    images, targets, aspects = [], [], []

    with np.load(path, allow_pickle=False) as arrays:
        ids = arrays["ids"].tolist()

        for index, image in enumerate(arrays["images"]):
            target, aspect = targets_for_composition(
                arrays[f"xy_{index}"],
                arrays[f"xyz_{index}"],
                image.shape[:2],
                config.grid_hw,
            )
            images.append(
                cv2.resize(image, (config.input_edge, config.input_edge)).transpose(
                    2, 0, 1
                )
            )
            targets.append(target)
            aspects.append(aspect)

    return np.stack(images), np.stack(targets), np.asarray(aspects, np.float32), ids


def source_identity():
    root = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(root)): file_hash(path)
        for path in (
            Path(__file__),
            root / "geometry/radix_address.py",
            root / "data/rgb_data.py",
            root / "geometry/resample.py",
            root / "aspect/shape.py",
        )
    }


def train(
    manifest,
    output,
    *,
    fixed_data=None,
    mode="radix",
    edge=384,
    grid_hw=(45, 31),
    channels=96,
    levels=12,
    beam_width=4,
    steps=2500,
    batch=8,
    seed=5219,
    device="cuda",
    resume=False,
    stop_after=None,
):
    if steps < 1 or batch < 1 or (stop_after is not None and stop_after < 1):
        raise ValueError("Positive training lengths and batch size are required")

    config = AddressConfig(edge, tuple(grid_hw), channels, levels, beam_width, mode)
    manifest = Path(manifest)
    output = Path(output)
    identity = {
        "schema": SCHEMA,
        "configuration": asdict(config),
        "manifest_sha256": file_hash(manifest),
        "fixed_data_sha256": file_hash(fixed_data) if fixed_data else None,
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "device_type": torch.device(device).type,
        "sources": source_identity(),
        "objective": "unweighted categorical NLL or mean coordinate L2; absolute log aspect",
    }
    # JSON canonicalization makes tuple/list identity comparisons stable on resume.
    identity = json.loads(json.dumps(identity, sort_keys=True))
    state_path = output / "state.pt"

    if output.exists() and not resume:
        raise ValueError("An existing experiment requires explicit matching resume")

    if resume and not state_path.is_file():
        raise ValueError("No recoverable training checkpoint exists")

    output.mkdir(parents=True, exist_ok=resume)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    model = SourceAddressModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    pages = None

    if fixed_data:
        images, targets, aspects, capture_ids = fixed_arrays(fixed_data, config)
        images = torch.from_numpy(images).to(device)
        targets = torch.from_numpy(targets).to(device)
        aspects = torch.from_numpy(aspects).to(device)
    else:
        pages = RGBPages(manifest, "train", seed=seed)
        capture_ids = [entry["id"] for entry in pages.entries]

    initial_feature_hash = hashlib.sha256()

    for name, value in model.state_dict().items():
        if name.startswith(("encoder.", "context.", "global_context.", "aspect.")):
            initial_feature_hash.update(name.encode())
            initial_feature_hash.update(value.detach().cpu().numpy().tobytes())

    start_step, history, seen = 0, [], set()

    if resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)

        if state["identity"] != identity:
            raise ValueError("Resume identity differs from the frozen experiment")

        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])

        if torch.device(device).type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)

        generator.bit_generator.state = json.loads(state["sampler_rng"])

        if pages is not None:
            pages.rng.bit_generator.state = json.loads(state["pages_rng"])

        start_step = state["step"]
        history = state["history"]
        seen = set(state["seen"])

    write_json(output / "identity.json", identity)
    start_time = time.monotonic()
    endpoint = min(steps, stop_after) if stop_after else steps

    for step in range(start_step + 1, endpoint + 1):
        indices = generator.integers(len(capture_ids), size=batch)
        seen.update(capture_ids[int(index)] for index in indices)

        if pages is None:
            image, target, aspect = images[indices], targets[indices], aspects[indices]
        else:
            batch_images, batch_targets, batch_aspects = [], [], []

            for index in indices:
                photo, _, xy = pages.composition(int(index))
                unit_xy, log_aspect = targets_for_composition(
                    xy,
                    pages.samples[int(index)]["xyz"],
                    photo.shape[:2],
                    config.grid_hw,
                )
                batch_images.append(cv2.resize(photo, (edge, edge)).transpose(2, 0, 1))
                batch_targets.append(unit_xy)
                batch_aspects.append(log_aspect)

            image = torch.as_tensor(np.stack(batch_images), device=device)
            target = torch.as_tensor(np.stack(batch_targets), device=device)
            aspect = torch.tensor(batch_aspects, device=device)

        progress = (step - 1) / max(steps - 1, 1)
        learning_rate = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * progress))

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        loss, terms = address_loss(model, image, target, aspect)

        if not torch.isfinite(loss):
            raise ValueError("The source-address objective became nonfinite")

        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)

        if not torch.isfinite(gradient):
            raise ValueError("The source-address gradient became nonfinite")

        optimizer.step()

        if step == 1 or step % 100 == 0 or step == endpoint:
            model.eval()

            with torch.no_grad():
                prediction, predicted_aspect = model(image)
                errors = torch.linalg.vector_norm(prediction - target, dim=-1) * 640
                record = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        key: float(value.detach()) for key, value in terms.items()
                    },
                    "free_running_training_prepared640_px": {
                        "median": float(errors.median()),
                        "p95": float(errors.quantile(0.95)),
                        "maximum": float(errors.max()),
                    },
                    "absolute_log_aspect": float(
                        (predicted_aspect - aspect).abs().mean()
                    ),
                    "seen_training_ids": len(seen),
                }

            history.append(record)
            print(json.dumps(record), flush=True)
            model.train()

        if step % 500 == 0 or step == endpoint:
            state = {
                "identity": identity,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state(device) if device != "cpu" else None
                ),
                "sampler_rng": json.dumps(generator.bit_generator.state),
                "pages_rng": (
                    json.dumps(pages.rng.bit_generator.state) if pages else None
                ),
                "history": history,
                "seen": sorted(seen),
            }
            temporary = state_path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(state_path)
            save_address_model(model, output / "model.pt")

    summary = {
        "identity": identity,
        "scope": (
            "fixed training capacity control"
            if fixed_data
            else "expanded training corpus"
        ),
        "completed_steps": endpoint,
        "complete": endpoint == steps,
        "final_training_minibatch": history[-1] if history else None,
        "initial_feature_sha256": initial_feature_hash.hexdigest(),
        "seen_training_ids": sorted(seen),
        "checkpoint_sha256": file_hash(output / "model.pt"),
        "resources": {
            "device": torch.cuda.get_device_name(device) if device != "cpu" else "cpu",
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device != "cpu" else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "segment_wall_seconds": time.monotonic() - start_time,
        },
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--manifest", required=True)
    prepare_parser.add_argument("--output", required=True)
    prepare_parser.add_argument("--seed", type=int, default=5219)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--manifest", required=True)
    train_parser.add_argument("--output", required=True)
    train_parser.add_argument("--fixed-data")
    train_parser.add_argument(
        "--mode", choices=("radix", "coordinate"), default="radix"
    )
    train_parser.add_argument("--edge", type=int, default=384)
    train_parser.add_argument("--grid-hw", type=int, nargs=2, default=(45, 31))
    train_parser.add_argument("--channels", type=int, default=96)
    train_parser.add_argument("--levels", type=int, default=12)
    train_parser.add_argument("--beam-width", type=int, default=4)
    train_parser.add_argument("--steps", type=int, default=2500)
    train_parser.add_argument("--batch", type=int, default=8)
    train_parser.add_argument("--seed", type=int, default=5219)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--resume", action="store_true")
    arguments = vars(parser.parse_args())
    operation = arguments.pop("operation")
    result = (
        prepare_fixed(**arguments) if operation == "prepare" else train(**arguments)
    )
    print(json.dumps(str(result) if isinstance(result, Path) else result), flush=True)


if __name__ == "__main__":
    main()
