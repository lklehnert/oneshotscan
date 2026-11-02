"""Training-eight capacity/control experiment for enforced C4 image symmetry."""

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

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.cyclic_equivariance import (
    CyclicConfig,
    CyclicPageMap,
    cyclic_objective,
    rotate_mapping,
    save_cyclic_model,
)


FIXED_DATA_SHA256 = "f7476cdc1ed773a993933ee205ddbd35baea7835abe49a08af85beebd840a341"
NATIVE_MANIFEST_SHA256 = (
    "24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286"
)


def load_fixed_geometry(data, manifest):
    data, manifest = Path(data), Path(manifest)
    path = data / "fixed-compositions.npz"

    if (
        file_hash(path) != FIXED_DATA_SHA256
        or file_hash(manifest) != NATIVE_MANIFEST_SHA256
    ):
        raise ValueError("The frozen training fixture or native-frame manifest changed")

    payload = load_rgb_manifest(manifest)
    entries = {entry["id"]: entry for entry in payload["samples"]}
    counts = {"doc3d": 0, "uvdoc-raw": 0}
    samples, xy, xyz = [], [], []

    with np.load(path, allow_pickle=False) as arrays:
        ids = arrays["ids"].tolist()
        images = arrays["images"].copy()

        if (
            len(ids) != 8
            or len(set(ids)) != 8
            or images.shape != (8, 640, 640, 3)
            or not np.isfinite(images).all()
            or images.min() < 0
            or images.max() > 1
        ):
            raise ValueError("The fixed training images or capture IDs are malformed")

        for index, identifier in enumerate(ids):
            entry = entries.get(identifier)

            if (
                entry is None
                or entry["split"] != "train"
                or entry["source_dataset"] not in counts
            ):
                raise ValueError(
                    "A fixed capture is outside the allowed training split"
                )

            counts[entry["source_dataset"]] += 1
            source_xy = arrays[f"xy_{index}"].copy()
            source_xyz = arrays[f"xyz_{index}"].copy()

            if (
                source_xy.ndim != 3
                or source_xy.shape[-1] != 2
                or source_xyz.shape != (*source_xy.shape[:2], 3)
                or not np.isfinite(source_xy).all()
                or not np.isfinite(source_xyz).all()
            ):
                raise ValueError("A frozen training geometry field is malformed")

            xy.append(source_xy)
            xyz.append(source_xyz)
            samples.append(
                {
                    "id": identifier,
                    "source_dataset": entry["source_dataset"],
                    "prepared_sample_sha256": entry["sha256"],
                }
            )

    if counts != {"doc3d": 4, "uvdoc-raw": 4}:
        raise ValueError(
            "The fixed data must contain four training captures per source"
        )

    identity = {
        "fixed_data_sha256": file_hash(path),
        "manifest_sha256": file_hash(manifest),
        "samples": samples,
        "training_captures_by_source": counts,
        "prepared_frame_hw": [640, 640],
    }
    return images, ids, xy, xyz, identity


def prepare_fixed_data(data, manifest, config):
    images, ids, xy, xyz, identity = load_fixed_geometry(data, manifest)
    resized = np.stack(
        [
            cv2.resize(
                image,
                (config.input_edge, config.input_edge),
                interpolation=cv2.INTER_AREA,
            )
            for image in images
        ]
    )
    targets, aspects, fine = [], [], []
    queries = unit_lattice((config.grid_edge, config.grid_edge))

    for source_xy, source_xyz in zip(xy, xyz):
        target, aspect = canonical_target(source_xy, source_xyz)
        target = target / 639
        targets.append(sample_grid(target, queries))
        aspects.append(math.log(aspect))
        fine.append(target)

    prepared = (
        torch.from_numpy(resized).permute(0, 3, 1, 2).contiguous().float(),
        torch.from_numpy(np.stack(targets)).float(),
        torch.tensor(aspects, dtype=torch.float32),
    )
    return prepared, ids, fine, identity


def summarize_errors(errors):
    errors = np.asarray(errors, dtype=float)
    return {
        "median": float(np.median(errors)),
        "p95": float(np.quantile(errors, 0.95)),
        "maximum": float(errors.max()),
    }


def score_training(model, prepared, fine, ids, device):
    model.eval()
    predictions, aspects = [], []

    with torch.inference_mode():
        for start in range(0, len(ids), 2):
            mapping, log_aspect = model(prepared[0][start : start + 2].to(device))
            predictions.extend(mapping.cpu().numpy())
            aspects.extend(log_aspect.cpu().numpy())

    query_errors, dense_errors, records = [], [], []
    queries = unit_lattice((177, 121))

    for index, prediction in enumerate(predictions):
        target = prepared[1][index].numpy()
        alternatives = [np.rot90(prediction, turns) for turns in range(4)]
        losses = [
            np.linalg.norm(value - target, axis=-1).mean() for value in alternatives
        ]
        turns = int(np.argmin(losses))
        aligned = alternatives[turns]
        query_error = np.linalg.norm((aligned - target) * 639, axis=-1)
        dense_prediction = sample_grid(aligned, queries)
        dense_target = sample_grid(fine[index], queries)
        dense_error = np.linalg.norm((dense_prediction - dense_target) * 639, axis=-1)
        query_error = np.where(
            np.isfinite(query_error), query_error, math.sqrt(2) * 640
        )
        dense_error = np.where(
            np.isfinite(dense_error), dense_error, math.sqrt(2) * 640
        )
        query_errors.extend(query_error.ravel())
        dense_errors.extend(dense_error.ravel())
        records.append(
            {
                "id": str(ids[index]),
                "post_prediction_annotation_gauge_turns": turns,
                "query_analysis640_px": summarize_errors(query_error),
                "dense_analysis640_px": summarize_errors(dense_error),
                "absolute_log_aspect": abs(
                    float(aspects[index]) * (-1) ** turns - float(prepared[2][index])
                ),
            }
        )

    model.train()
    return {
        "query_analysis640_px": summarize_errors(query_errors),
        "dense_analysis640_px": summarize_errors(dense_errors),
        "captures": records,
        "qualifies_scanner_accuracy": False,
        "support_policy": "raw finite training-map error; not source-pixel resampling qualification",
    }


def train(
    data,
    manifest,
    output,
    *,
    steps=2500,
    device="cuda",
    mode="cyclic",
    input_edge=257,
    grid_edge=33,
    seed=37321,
):
    output = Path(output)
    config = CyclicConfig(input_edge=input_edge, grid_edge=grid_edge, mode=mode)

    if type(steps) is not int or not 1 <= steps <= 100000:
        raise ValueError("Training control requires one to 100000 reviewed steps")

    if output.exists() or output.is_symlink():
        raise FileExistsError("Cyclic training requires a fresh output directory")

    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Requested cyclic training device is unavailable")

    if device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (
        ":4096:8",
        ":16:8",
    ):
        raise ValueError(
            "Deterministic CUDA requires a reviewed CUBLAS workspace setting"
        )

    prepared, ids, fine, identity = prepare_fixed_data(data, manifest, config)
    sources = [sample["source_dataset"] for sample in identity["samples"]]
    pools = [
        np.flatnonzero(np.asarray(sources) == source)
        for source in ("doc3d", "uvdoc-raw")
    ]

    if len(ids) != 8 or any(len(pool) != 4 for pool in pools):
        raise ValueError("The capacity control requires four captures from each source")

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CyclicPageMap(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=1e-5
    )
    output.mkdir()
    write_json(
        output / "identity.json",
        {"data": identity, "configuration": asdict(config), "seed": seed},
    )
    initial = score_training(model, prepared, fine, ids, device)
    draw_hash = hashlib.sha256()
    started = time.monotonic()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    with (output / "training.jsonl").open("x") as trace:
        for step in range(1, steps + 1):
            rng = np.random.default_rng(seed + 104729 * step)
            indices = np.concatenate(
                [rng.choice(pool, 2, replace=False) for pool in pools]
            )
            turns = int(rng.integers(0, 4))
            draw_hash.update(indices.astype("<i8").tobytes())
            draw_hash.update(bytes([turns]))
            images = torch.rot90(prepared[0][indices].to(device), turns, dims=(-2, -1))
            targets = rotate_mapping(prepared[1][indices].to(device), turns)
            aspects = (-1) ** turns * prepared[2][indices].to(device)
            loss, _ = cyclic_objective(model(images), targets, aspects)

            if not torch.isfinite(loss):
                raise RuntimeError("Cyclic training encountered a nonfinite loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            schedule.step()

            if step == 1 or step % 250 == 0 or step == steps:
                score = score_training(model, prepared, fine, ids, device)
                record = {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "score": score,
                }
                trace.write(json.dumps(record) + "\n")
                trace.flush()
                print(
                    json.dumps(
                        {
                            "step": step,
                            "query": score["query_analysis640_px"],
                            "dense": score["dense_analysis640_px"],
                        }
                    ),
                    flush=True,
                )
                temporary = output / "recovery.pt.tmp"
                torch.save(
                    {
                        "configuration": asdict(config),
                        "data_identity": identity,
                        "step": step,
                        "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(),
                        "torch_rng": torch.random.get_rng_state(),
                        "cuda_rng": (
                            torch.cuda.get_rng_state_all() if device == "cuda" else []
                        ),
                    },
                    temporary,
                )
                os.replace(temporary, output / "recovery.pt")

    if device == "cuda":
        torch.cuda.synchronize()

    wall = time.monotonic() - started
    final = score_training(model, prepared, fine, ids, device)
    save_cyclic_model(output / "model.pt", model)
    source_hashes = {
        "training": file_hash(Path(__file__)),
        "network": file_hash(
            Path(__file__).parents[1] / "geometry/cyclic_equivariance.py"
        ),
    }
    summary = {
        "schema": "oneshotscan-cyclic-training-eight-v1",
        "complete": True,
        "qualifies_scanner_accuracy": False,
        "configuration": asdict(config),
        "data": identity,
        "prepared_rgb_sha256": hashlib.sha256(
            prepared[0].numpy().tobytes()
        ).hexdigest(),
        "draw_schedule_sha256": draw_hash.hexdigest(),
        "pairing": "same frozen data and draw/rotation schedule; independent initial parameter shapes",
        "captures": len(ids),
        "capture_ids": [str(identifier) for identifier in ids],
        "steps": steps,
        "batch_size": 4,
        "seed": seed,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "initial": initial,
        "final": final,
        "wall_seconds": wall,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else 0
        ),
        "peak_process_rss_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "model_sha256": file_hash(output / "model.pt"),
        "source_sha256": source_hashes,
    }
    write_json(output / "summary.json", summary)
    print(
        "SUMMARY",
        output / "summary.json",
        file_hash(output / "summary.json"),
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--mode", choices=("cyclic", "conventional-control"), default="cyclic"
    )
    parser.add_argument("--input-edge", type=int, default=257)
    parser.add_argument("--grid-edge", type=int, default=33)
    parser.add_argument("--seed", type=int, default=37321)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
