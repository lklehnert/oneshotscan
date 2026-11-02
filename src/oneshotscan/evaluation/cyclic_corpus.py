"""Paired full-corpus experiment for an exact quarter-turn learning constraint."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.joint_potential_data import load_cache, stream_hash
from oneshotscan.data.rgb_data import load_rgb_manifest
from oneshotscan.evaluation.content_library import (
    MANIFEST_SHA256,
    validate_training_rows,
)
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.cyclic_equivariance import (
    CyclicConfig,
    CyclicPageMap,
    cyclic_objective,
    rotate_mapping,
    save_cyclic_model,
)
from oneshotscan.geometry.cyclic_preprocessing import (
    NORMALIZATION,
    corner_to_extent,
    prepare_images,
)


SCHEMA = "oneshotscan-cyclic-corpus-v1"


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = (
        "evaluation/cyclic_corpus.py",
        "evaluation/content_library.py",
        "geometry/cyclic_equivariance.py",
        "geometry/cyclic_preprocessing.py",
        "data/joint_potential_data.py",
        "data/rgb_data.py",
    )
    return {name: stream_hash(root / name) for name in names}


def load_training(cache, manifest, config):
    """Verify every cached row; interpolate only labels into the square lattice."""
    manifest = Path(manifest)

    if stream_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The provenance-checked native-frame manifest changed")

    payload = load_rgb_manifest(manifest)
    report, arrays = load_cache(cache)
    validate_training_rows(report, payload, stream_hash(manifest))
    configuration = report["identity"]["configuration"]
    views = report["identity"]["views_per_capture"]
    pairs = [(row["id"], row["view"]) for row in report["records"]]
    expected_pairs = {
        (identifier, view)
        for identifier in report["identity"]["training_ids"]
        for view in range(views)
    }

    if (
        configuration["analysis_edge"] != 640
        or report["rows"] != len(pairs)
        or len(set(pairs)) != len(pairs)
        or set(pairs) != expected_pairs
        or arrays["images"].dtype != np.uint8
        or arrays["images"].shape
        != (len(pairs), 3, configuration["image_edge"], configuration["image_edge"])
    ):
        raise ValueError("Cached row coverage or coordinate frame differs")

    queries = unit_lattice((config.grid_edge, config.grid_edge))
    fields = []

    for row in arrays["targets"]:
        field = row.reshape(*configuration["grid_hw"], 2)
        fields.append(sample_grid(corner_to_extent(field), queries))

    fields = np.asarray(fields, dtype=np.float32)
    aspects = np.array(arrays["log_aspect"], dtype=np.float32, copy=True)

    if not np.isfinite(fields).all() or not np.isfinite(aspects).all():
        raise ValueError("Cached targets must be finite; no rows were excluded")

    return report, arrays["images"], torch.from_numpy(fields), torch.from_numpy(aspects)


def balanced_draw(pools, seed, step, batch):
    rng = np.random.default_rng(seed + 104729 * step)
    selected = np.concatenate(
        [rng.choice(pool, batch // 2, replace=False) for pool in pools]
    ).astype("<i8")
    return selected, int(rng.integers(0, 4))


def train(
    cache,
    manifest,
    output,
    *,
    mode="cyclic",
    steps=50000,
    batch=4,
    input_edge=513,
    grid_edge=33,
    seed=37321,
    device="cuda",
    resume=False,
):
    if (
        type(steps) is not int
        or not 1 <= steps <= 200000
        or type(batch) is not int
        or not 2 <= batch <= 16
        or batch % 2
        or type(seed) is not int
        or seed < 0
        or device not in ("cpu", "cuda")
    ):
        raise ValueError("Training needs bounded steps, an even batch and a valid seed")

    if device == "cuda" and (
        not torch.cuda.is_available()
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8")
    ):
        raise ValueError(
            "Deterministic CUDA requires a GPU and CUBLAS workspace setting"
        )

    config = CyclicConfig(input_edge=input_edge, grid_edge=grid_edge, mode=mode)
    output = Path(output)

    if output.is_symlink() or output.exists() != resume:
        raise FileExistsError(
            "Use a fresh output or explicitly resume an incomplete run"
        )

    if resume and (output / "summary.json").exists():
        raise ValueError("A completed run must not be resumed")

    report, images, fields, aspects = load_training(cache, manifest, config)
    sources = np.asarray([row["source_dataset"] for row in report["records"]])
    pools = [np.flatnonzero(sources == source) for source in ("doc3d", "uvdoc-raw")]

    if any(len(pool) < batch // 2 for pool in pools):
        raise ValueError("Each source must contain enough distinct cached rows")

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CyclicPageMap(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    identity = {
        "schema": SCHEMA,
        "configuration": asdict(config),
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "device_type": device,
        "normalization": NORMALIZATION,
        "loss_coordinate_scale": 640,
        "manifest_sha256": stream_hash(manifest),
        "cache_report_sha256": stream_hash(Path(cache) / "report.json"),
        "source_sha256": source_identity(),
        "initialization": "from scratch; no previous checkpoint or shared initial weights",
        "pairing": "same cache, balanced draws, quarter turns, objective and optimizer",
        "preprocessing": "bilinear antialiased pixel-extent resize; existing uint8 RGB/255",
        "training_validation_capture_overlap": report[
            "training_validation_capture_overlap"
        ],
    }
    start = 0
    seen = {source: set() for source in ("doc3d", "uvdoc-raw")}

    if resume:
        saved = torch.load(output / "last.pt", map_location=device, weights_only=True)

        if saved["identity"] != identity or not 0 < saved["step"] < steps:
            raise ValueError("Resume identity differs or the checkpoint is complete")

        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        seen = {name: set(ids) for name, ids in saved["seen_training_ids"].items()}
        start = saved["step"]
    else:
        output.mkdir()
        write_json(output / "identity.json", identity)

    # Keep the existing cache resident as uint8; expand only the selected batch.
    pixels = torch.from_numpy(np.array(images, copy=True)).to(device)
    fields, aspects = fields.to(device), aspects.to(device)
    draw_hash = hashlib.sha256()

    for step in range(1, start + 1):
        selected, turns = balanced_draw(pools, seed, step, batch)
        draw_hash.update(selected.tobytes())
        draw_hash.update(bytes([turns]))

    if resume and draw_hash.hexdigest() != saved["draw_schedule_sha256"]:
        raise ValueError("Resume draw history differs from the deterministic schedule")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    started = time.monotonic()
    final = None

    with (output / "training.jsonl").open("a" if resume else "x") as journal:
        for step in range(start + 1, steps + 1):
            selected, turns = balanced_draw(pools, seed, step, batch)
            draw_hash.update(selected.tobytes())
            draw_hash.update(bytes([turns]))
            indices = torch.as_tensor(selected, device=device)
            image = prepare_images(pixels[indices].float() / 255, input_edge)
            image = torch.rot90(image, turns, dims=(-2, -1))
            target = rotate_mapping(fields[indices], turns)
            target_aspect = (-1) ** turns * aspects[indices]
            learning_rate = 1e-5 + (8e-4 - 1e-5) * 0.5 * (
                1 + math.cos(math.pi * step / steps)
            )

            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            optimizer.zero_grad(set_to_none=True)
            loss, terms = cyclic_objective(
                model(image), target, target_aspect, coordinate_scale=640
            )

            if not torch.isfinite(loss):
                raise ValueError("The corpus objective became nonfinite")

            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5, error_if_nonfinite=True
            )
            optimizer.step()

            for index in selected:
                record = report["records"][int(index)]
                seen[record["source_dataset"]].add(record["id"])

            if step == 1 or step % 250 == 0 or step == steps:
                final = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "gradient_norm_before_clip": float(gradient),
                    "learning_rate": learning_rate,
                    "seen_training_ids_by_source": {
                        name: len(ids) for name, ids in seen.items()
                    },
                    "compositions_presented": step * batch,
                    "segment_wall_seconds": time.monotonic() - started,
                }
                journal.write(json.dumps(final) + "\n")
                journal.flush()
                print(json.dumps(final), flush=True)

            if step % 2500 == 0 or step in (1, steps):
                temporary = output / "last.pt.tmp"
                torch.save(
                    {
                        "identity": identity,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "seen_training_ids": {
                            name: sorted(ids) for name, ids in seen.items()
                        },
                        "draw_schedule_sha256": draw_hash.hexdigest(),
                    },
                    temporary,
                )
                temporary.replace(output / "last.pt")

    if device == "cuda":
        torch.cuda.synchronize()

    save_cyclic_model(output / "model.pt", model)
    summary = {
        "schema": SCHEMA,
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "qualifies_scanner_accuracy": False,
        "normalization": NORMALIZATION,
        "training_captures_by_source": report["training_captures_by_source"],
        "seen_training_ids_by_source": {name: len(ids) for name, ids in seen.items()},
        "parameters": sum(value.numel() for value in model.parameters()),
        "draw_schedule_sha256": draw_hash.hexdigest(),
        "final_training_minibatch": final,
        "model_sha256": stream_hash(output / "model.pt"),
        "resources": {
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated() if device == "cuda" else 0
            ),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "segment_wall_seconds": time.monotonic() - started,
        },
    }
    write_json(output / "summary.json", summary)
    print(
        "SUMMARY",
        output / "summary.json",
        stream_hash(output / "summary.json"),
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode", choices=("cyclic", "conventional-control"), default="cyclic"
    )
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--input-edge", type=int, default=513)
    parser.add_argument("--grid-edge", type=int, default=33)
    parser.add_argument("--seed", type=int, default=37321)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
