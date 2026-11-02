"""Matched full-corpus tests of RGB mapping connections and coordinates."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.joint_potential_data import load_cache, stream_hash
from oneshotscan.data.rgb_data import load_rgb_manifest
from oneshotscan.evaluation.connection_training_control import objective
from oneshotscan.geometry.connection_rgb import (
    ConnectionRGB,
    ConnectionRGBConfig,
    initial_feature_hash,
    save_connection_rgb,
)
from oneshotscan.geometry.mapping_connection import connection_targets, gauge_indices


SCHEMA = "oneshotscan-mapping-connection-corpus-v1"


def source_identity():
    root = Path(__file__).resolve().parents[1]
    names = (
        "evaluation/connection_corpus.py",
        "evaluation/connection_training_control.py",
        "geometry/connection_rgb.py",
        "geometry/mapping_connection.py",
        "data/joint_potential_data.py",
        "data/rgb_data.py",
    )
    return {name: stream_hash(root / name) for name in names}


def load_training(cache, manifest, config):
    """Reuse verified uint8 RGB; create only in-memory derivative targets."""
    manifest = Path(manifest)
    payload = load_rgb_manifest(manifest)
    report, arrays = load_cache(cache)
    identity = report["identity"]
    expected = {
        entry["id"]: entry for entry in payload["samples"] if entry["split"] == "train"
    }
    validation = {
        entry["id"] for entry in payload["samples"] if entry["split"] == "validation"
    }

    if (
        identity["manifest_sha256"] != stream_hash(manifest)
        or set(identity["training_ids"]) != set(expected)
        or set(identity["validation_ids"]) != validation
        or set(expected) & validation
        or not validation
        or {entry["source_dataset"] for entry in expected.values()}
        != {"doc3d", "uvdoc-raw"}
        or config.input_edge != identity["configuration"]["image_edge"]
        or list(config.grid_hw) != identity["configuration"]["grid_hw"]
        or report["captures"] != len(expected)
    ):
        raise ValueError("Training cache provenance, split or geometry differs")

    seen = set()

    for row, record in enumerate(report["records"]):
        entry = expected.get(record["id"])

        if (
            record["row"] != row
            or entry is None
            or record["source_dataset"] != entry["source_dataset"]
            or record["prepared_sample_sha256"] != entry["sha256"]
        ):
            raise ValueError(
                "A cached row does not identify an allowed training sample"
            )

        seen.add(record["id"])

    if seen != set(expected):
        raise ValueError("The cache omits training captures")

    fields = np.array(arrays["targets"], copy=True).reshape(-1, *config.grid_hw, 2)
    encoded = np.empty((*fields.shape[:3], 3, 2), dtype=np.float32)

    for row, field in enumerate(fields):
        try:
            coefficients = connection_targets(field)
        except ValueError as error:
            raise ValueError(
                f"Unsupported training Jacobian at row {row}; no row was excluded"
            ) from error

        encoded[row] = np.arcsinh(coefficients / config.coefficient_scale)

    if not np.isfinite(encoded).all():
        raise ValueError("Connection encoding produced nonfinite training targets")

    anchors = fields.reshape(len(fields), -1, 2)[:, gauge_indices(config.grid_hw)]
    targets = {
        "fields": torch.from_numpy(fields),
        "encoded": torch.from_numpy(encoded),
        "anchors": torch.from_numpy(anchors.copy()),
        "aspect": torch.from_numpy(np.array(arrays["log_aspect"], copy=True)),
    }
    return report, arrays["images"], targets


def train(
    cache,
    manifest,
    output,
    *,
    mode="connection",
    steps=50000,
    batch=4,
    input_edge=512,
    seed=30217,
    device="cuda",
    resume=False,
):
    if (
        type(steps) is not int
        or not 1 <= steps <= 200000
        or type(batch) is not int
        or not 1 <= batch <= 32
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Training needs bounded positive step and batch counts")

    config = ConnectionRGBConfig(mode=mode, input_edge=input_edge)
    output = Path(output)

    if output.exists() != resume:
        raise FileExistsError("Use a new output or resume a verified incomplete run")

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    report, images, targets = load_training(cache, manifest, config)
    device = torch.device(device)
    targets = {name: value.to(device) for name, value in targets.items()}
    model = ConnectionRGB(config).to(device)
    feature_hash = initial_feature_hash(model)
    identity = {
        "schema": SCHEMA,
        "configuration": asdict(config),
        "steps": steps,
        "batch": batch,
        "seed": seed,
        "device_type": device.type,
        "cache_report_sha256": stream_hash(Path(cache) / "report.json"),
        "manifest_sha256": stream_hash(manifest),
        "sources": source_identity(),
        "initial_feature_sha256": feature_hash,
        "initialization": "from scratch; no previous mapper or checkpoint",
        "objective": (
            "10*MSE(asinh connection/4) or coordinate Euclidean analysis640 error; "
            "mean three-anchor Euclidean analysis640 error; absolute log aspect"
        ),
        "rows_per_step": "seed + 104729 * step; identical across matched arms",
        "image_encoding": "existing uint8 RGB divided by 255; no new RGB cache",
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    start = 0

    if resume:
        saved = torch.load(output / "last.pt", map_location=device, weights_only=True)

        if saved["identity"] != identity or not 0 < saved["step"] < steps:
            raise ValueError("Resume identity differs or the checkpoint is complete")

        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
    else:
        output.mkdir()
        write_json(output / "identity.json", identity)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.monotonic()
    counts = {"doc3d": set(), "uvdoc-raw": set()}

    if resume:
        for source, identifiers in saved["seen_training_ids"].items():
            counts[source].update(identifiers)

    final = None

    with (output / "training.jsonl").open("a" if resume else "x") as journal:
        for step in range(start + 1, steps + 1):
            rng = np.random.default_rng(seed + 104729 * step)
            selected = rng.integers(0, len(images), size=batch)
            pixels = torch.from_numpy(np.array(images[selected], copy=True))
            pixels = pixels.to(device=device, dtype=torch.float32) / 255
            indices = torch.as_tensor(selected, device=device)
            labels = {name: values[indices] for name, values in targets.items()}

            for index in selected:
                record = report["records"][int(index)]
                counts[record["source_dataset"]].add(record["id"])

            learning_rate = 1e-5 + 0.5 * (3e-4 - 1e-5) * (
                1 + math.cos(math.pi * step / steps)
            )

            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            optimizer.zero_grad(set_to_none=True)
            prediction = model(pixels)
            loss, terms = objective(prediction, labels, config)

            if not torch.isfinite(loss):
                raise ValueError("The full-corpus objective became nonfinite")

            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10, error_if_nonfinite=True
            )
            optimizer.step()

            if step % 100 == 0 or step in (1, steps):
                final = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "terms": {
                        name: float(value.detach()) for name, value in terms.items()
                    },
                    "gradient_norm_before_clip": float(gradient),
                    "learning_rate": learning_rate,
                    "seen_training_ids_by_source": {
                        source: len(identifiers)
                        for source, identifiers in counts.items()
                    },
                    "compositions_presented": step * batch,
                    "segment_wall_seconds": time.monotonic() - started,
                }
                journal.write(json.dumps(final) + "\n")
                journal.flush()
                print(json.dumps(final), flush=True)

            if step % 2500 == 0 or step == steps:
                temporary = output / "last.pt.tmp"
                torch.save(
                    {
                        "identity": identity,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "seen_training_ids": {
                            source: sorted(identifiers)
                            for source, identifiers in counts.items()
                        },
                    },
                    temporary,
                )
                temporary.replace(output / "last.pt")

    save_connection_rgb(output / "model.pt", model)
    summary = {
        "identity": identity,
        "complete": True,
        "completed_steps": steps,
        "qualifies_scanner_accuracy": False,
        "training_captures_by_source": report["training_captures_by_source"],
        "seen_training_ids_by_source": {
            source: len(identifiers) for source, identifiers in counts.items()
        },
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "final_training_minibatch": final,
        "model_sha256": stream_hash(output / "model.pt"),
        "resources": {
            "device": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
            ),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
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
        "--mode", choices=("connection", "coordinate-control"), default="connection"
    )
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--input-edge", type=int, default=512)
    parser.add_argument("--seed", type=int, default=30217)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
