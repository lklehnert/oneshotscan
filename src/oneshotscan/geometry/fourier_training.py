"""Supervised RGB Fourier-operator trials and complete native evaluation."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch

from oneshotscan.data.fourier_data import (
    compose_training_batch,
    file_sha256,
    load_training_pages,
)
from oneshotscan.data.io import write_json
from oneshotscan.geometry.fourier_operator import (
    FOURIER_SCHEMA,
    FourierGeometry,
    FourierGeometryConfig,
    checkpoint_payload,
    save_fourier_geometry,
)


IMPLEMENTATION_FILES = (
    "data/fourier_data.py",
    "geometry/fourier_operator.py",
    "geometry/fourier_training.py",
    "pipeline/fourier_scanner.py",
)


def implementation_hashes():
    package = Path(__file__).resolve().parents[1]
    return {name: file_sha256(package / name) for name in IMPLEMENTATION_FILES}


def geometry_loss(grid, log_aspect, target, target_aspect, source_hw):
    scale = grid.new_tensor([source_hw[1], source_hw[0]])[None, :, None, None]
    distance = torch.linalg.vector_norm((grid - target) * scale, dim=1)
    flat = distance.flatten(1)
    tail_size = max(1, math.ceil(flat.shape[1] * 0.1))
    tail = flat.topk(tail_size, dim=1, sorted=False).values.mean()
    perimeter = torch.cat(
        (
            distance[:, 0],
            distance[:, -1],
            distance[:, 1:-1, 0],
            distance[:, 1:-1, -1],
        ),
        dim=1,
    ).mean()
    aspect = (log_aspect - target_aspect).abs().mean()
    average = distance.mean()
    loss = average + 0.5 * tail + 0.5 * perimeter + 10 * aspect
    return (
        loss,
        {
            "mean_prepared_px": average,
            "tail_10_percent_prepared_px": tail,
            "perimeter_prepared_px": perimeter,
            "absolute_log_aspect": aspect,
        },
        distance,
    )


def learning_rate(step, total_steps, fixed_eight):
    initial = 5e-4 if fixed_eight else 3e-4
    warmup = max(1, min(500, total_steps // 10))

    if step <= warmup:
        return initial * (0.1 + 0.9 * step / warmup)

    fraction = (step - warmup) / max(1, total_steps - warmup)
    return initial * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)


def save_training_state(path, model, optimizer, state):
    payload = checkpoint_payload(model, state["provenance"])
    payload.update(state)
    payload["optimizer"] = optimizer.state_dict()
    payload["torch_rng"] = torch.get_rng_state()
    on_cuda = next(model.parameters()).device.type == "cuda"
    payload["cuda_rng"] = torch.cuda.get_rng_state_all() if on_cuda else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def batch_measurement(model, batch, source_hw):
    with torch.no_grad():
        grid, log_aspect = model(batch[0])
        loss, terms, distances = geometry_loss(
            grid, log_aspect, batch[1], batch[2], source_hw
        )
        quantiles = torch.quantile(
            distances.flatten(), distances.new_tensor([0.5, 0.95])
        )

    return {
        "loss": float(loss),
        "terms": {name: float(value) for name, value in terms.items()},
        "mapping_training_prepared_px": {
            "median": float(quantiles[0]),
            "p95": float(quantiles[1]),
            "maximum": float(distances.max()),
        },
        "aspect_relative_error_median": float(
            (torch.exp(log_aspect - batch[2]) - 1).abs().median()
        ),
    }


def train(
    manifest,
    output,
    *,
    config=None,
    steps=25000,
    batch_size=4,
    fixed_eight=False,
    seed=6211,
    device="cuda",
    resume=False,
    segment_steps=None,
):
    config = config or FourierGeometryConfig()
    output = Path(output)
    checkpoint = output / "checkpoint.pt"
    started = time.perf_counter()

    if (
        type(steps) is not int
        or steps < 1
        or type(batch_size) is not int
        or batch_size < 1
        or type(seed) is not int
        or seed < 0
        or (
            segment_steps is not None
            and (type(segment_steps) is not int or segment_steps < 1)
        )
    ):
        raise ValueError("Positive training sizes and a nonnegative seed are required")

    if (not resume and output.exists()) or (resume and not checkpoint.is_file()):
        raise ValueError(
            "A fresh directory or an existing explicit resume checkpoint is required"
        )

    if (output / "summary.json").exists():
        raise ValueError("A completed trial must not be resumed")

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    device = torch.device(device)
    model = FourierGeometry(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate(1, steps, fixed_eight), weight_decay=1e-4
    )
    pages, provenance = load_training_pages(manifest, seed, fixed_eight=fixed_eight)
    pages.rng = np.random.default_rng(seed + 19)
    sampler = np.random.default_rng(seed + 29)
    fixed_batch = None

    if fixed_eight:
        fixed_batch = compose_training_batch(
            pages, range(len(pages.entries)), config.input_edge, config.grid_hw
        )
        provenance["fixed_batch_sha256"] = [
            hashlib.sha256(value.numpy().tobytes()).hexdigest() for value in fixed_batch
        ]
        fixed_batch = tuple(value.to(device) for value in fixed_batch)

    effective_batch = len(pages.entries) if fixed_eight else batch_size
    identity = {
        "configuration": asdict(config),
        "steps": steps,
        "effective_batch_size": effective_batch,
        "seed": seed,
        "provenance": json.loads(json.dumps(provenance)),
        "implementation_sha256": implementation_hashes(),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "device_type": device.type,
    }
    identity_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    provenance["implementation_sha256"] = identity["implementation_sha256"]
    start_step = 0
    history = []
    seen = set()
    previous_wall = 0.0
    hardware_segments = []

    if resume:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)

        if (
            payload.get("schema") != FOURIER_SCHEMA
            or payload["identity_sha256"] != identity_hash
        ):
            raise ValueError(
                "Checkpoint configuration, data, code or runtime identity changed"
            )

        start_step = payload["step"]

        if start_step >= steps:
            raise ValueError("The saved optimizer run already reached its target step")

        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        sampler.bit_generator.state = json.loads(payload["sampler_rng_json"])
        pages.rng.bit_generator.state = json.loads(payload["composition_rng_json"])
        torch.set_rng_state(payload["torch_rng"])

        if device.type == "cuda":
            torch.cuda.set_rng_state_all(payload["cuda_rng"])

        history = payload["history"]
        seen = set(payload["seen_training_ids"])
        previous_wall = payload["optimizer_wall_seconds"]
        hardware_segments = payload["hardware_segments"]
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "identity.json", identity)

    hardware_segments.append(
        {
            "starting_step": start_step,
            "device": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
            ),
            "resumed": resume,
        }
    )
    model.train()
    source_groups = {
        source: [
            index
            for index, entry in enumerate(pages.entries)
            if entry["source_dataset"] == source
        ]
        for source in ("doc3d", "uvdoc-raw")
    }
    finish_at = min(steps, start_step + segment_steps) if segment_steps else steps
    optimizer_started = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(start_step + 1, finish_at + 1):
        if fixed_batch is not None:
            indices = list(range(len(pages.entries)))
            batch = fixed_batch
        else:
            source_names = ("doc3d", "uvdoc-raw")
            indices = [
                int(
                    sampler.choice(
                        source_groups[source_names[int(sampler.integers(2))]]
                    )
                )
                for _ in range(batch_size)
            ]
            batch = compose_training_batch(
                pages, indices, config.input_edge, config.grid_hw
            )
            batch = tuple(value.to(device) for value in batch)

        seen.update(pages.entries[index]["id"] for index in indices)
        rate = learning_rate(step, steps, fixed_eight)

        for group in optimizer.param_groups:
            group["lr"] = rate

        optimizer.zero_grad(set_to_none=True)
        grid, log_aspect = model(batch[0])
        loss, _, _ = geometry_loss(grid, log_aspect, batch[1], batch[2], pages.input_hw)

        if not torch.isfinite(loss):
            raise FloatingPointError("Training produced a nonfinite geometry loss")

        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)

        if not torch.isfinite(norm):
            raise FloatingPointError("Training produced nonfinite parameter gradients")

        optimizer.step()

        if step % 100 == 0 or step == finish_at:
            measured = batch_measurement(model, batch, pages.input_hw)
            record = {
                "step": step,
                **measured,
                "learning_rate": rate,
                "seen_training_ids": len(seen),
                "compositions_presented": step * effective_batch,
                "optimizer_wall_seconds": previous_wall
                + time.perf_counter()
                - optimizer_started,
            }
            history.append(record)
            write_json(output / "training-history.json", history)
            print(json.dumps(record), flush=True)

        if step % 500 == 0 or step == finish_at:
            state = {
                "provenance": provenance,
                "identity_sha256": identity_hash,
                "step": step,
                "history": history,
                "seen_training_ids": sorted(seen),
                "optimizer_wall_seconds": previous_wall
                + time.perf_counter()
                - optimizer_started,
                "hardware_segments": hardware_segments,
                "sampler_rng_json": json.dumps(sampler.bit_generator.state),
                "composition_rng_json": json.dumps(pages.rng.bit_generator.state),
            }
            save_training_state(checkpoint, model, optimizer, state)

    complete = finish_at == steps
    summary = {
        "scope": (
            "Fixed training compositions only"
            if fixed_eight
            else "Current training minibatch only"
        ),
        "qualifies_native_accuracy": False,
        "complete": complete,
        "configuration": asdict(config),
        "identity_sha256": identity_hash,
        "provenance": provenance,
        "final": history[-1],
        "history": history,
        "hardware_segments": hardware_segments,
        "checkpoint_sha256": file_sha256(checkpoint),
        "parameters_real_scalar": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "resources": {
            "segment_wall_seconds": time.perf_counter() - started,
            "optimizer_wall_seconds": previous_wall
            + time.perf_counter()
            - optimizer_started,
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            ),
        },
    }

    if complete:
        summary["model_sha256"] = save_fourier_geometry(
            model, output / "geometry.pt", provenance
        )

    summary_path = output / ("summary.json" if complete else "segment-summary.json")
    write_json(summary_path, summary)
    print("SUMMARY", str(summary_path), file_sha256(summary_path), flush=True)
    return summary


def evaluate(
    checkpoint, manifest, native_rgb_root, output, *, device="cuda", resume=False
):
    from oneshotscan.evaluation.rgb_scanner import evaluate_rgb_scanner
    from oneshotscan.pipeline.fourier_scanner import FourierGeometryScanner

    scanner = FourierGeometryScanner(checkpoint, device=device)
    return evaluate_rgb_scanner(
        scanner, manifest, native_rgb_root, output, resume=resume
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--manifest", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--steps", type=int, default=25000)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--input-edge", type=int, default=640)
    training.add_argument("--fixed-eight", action="store_true")
    training.add_argument("--seed", type=int, default=6211)
    training.add_argument("--device", default="cuda")
    training.add_argument("--resume", action="store_true")
    training.add_argument("--segment-steps", type=int)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--native-rgb-root", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--device", default="cuda")
    evaluation.add_argument("--resume", action="store_true")
    arguments = vars(parser.parse_args())
    command = arguments.pop("command")

    if command == "train":
        edge = arguments.pop("input_edge")
        train(**arguments, config=FourierGeometryConfig(input_edge=edge))
    else:
        evaluate(**arguments)


if __name__ == "__main__":
    main()
