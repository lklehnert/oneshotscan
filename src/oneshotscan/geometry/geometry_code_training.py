"""Train geometry-code representation controls on audited document labels."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.geometry_code_data import GeometryCodePages
from oneshotscan.geometry.geometry_codes import (
    GeometryCodeAutoencoder,
    geometry_code_loss,
)


SCHEMA = "oneshotscan-geometry-code-representation-v1"


def _source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {
        name: file_hash(package / name)
        for name in (
            "geometry/geometry_codes.py",
            "geometry/geometry_code_data.py",
            "geometry/geometry_code_training.py",
            "data/rgb_data.py",
            "aspect/shape.py",
        )
    }


def _tensor_state_hash(model):
    digest = hashlib.sha256()

    for name, value in sorted(model.state_dict().items()):
        if name.startswith("quantizer."):
            continue

        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def _atomic_torch_save(path, payload):
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _write_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")

    os.replace(temporary, path)


def _rng_state(rng, device):
    return {
        "numpy": rng.bit_generator.state,
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def _restore_rng(state, rng, device):
    rng.bit_generator.state = state["numpy"]
    torch.set_rng_state(state["torch"].cpu())

    if device.type == "cuda":
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def train_geometry_codes(
    manifest,
    output,
    *,
    manifest_sha256,
    mode,
    steps=20000,
    batch_size=8,
    seed=7523,
    learning_rate=2e-4,
    device="cuda",
    grid_hw=(177, 121),
    dimensions=128,
    codes=1024,
    levels=4,
    save_every=500,
    diagnostic_ids=(),
    resume=False,
):
    """Train a representation only; no RGB scanner accuracy is measured here."""
    integer_values = (steps, batch_size, dimensions, codes, levels, save_every)

    if (
        mode not in {"continuous", "rvq"}
        or any(type(value) is not int or value < 1 for value in integer_values)
        or type(seed) is not int
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or len(diagnostic_ids) > 8
    ):
        raise ValueError("Invalid geometry representation training configuration")

    manifest = Path(manifest).resolve()
    output = Path(output).resolve()

    if file_hash(manifest) != manifest_sha256:
        raise ValueError(
            "The geometry corpus manifest does not match its declared hash"
        )

    started = perf_counter()
    pages = GeometryCodePages(manifest, "train", grid_hw=grid_hw)
    source_counts = dict(Counter(entry["source_dataset"] for entry in pages.entries))

    if len(pages) != 2111 or source_counts != {"doc3d": 1337, "uvdoc-raw": 774}:
        raise ValueError(
            "The matched expanded 2111-capture Doc3D/UVDoc corpus is required"
        )

    available = {entry["id"]: index for index, entry in enumerate(pages.entries)}

    if len(available) != len(pages) or set(diagnostic_ids) - set(available):
        raise ValueError("Diagnostic identities must be unique training-corpus members")

    if diagnostic_ids:
        indices = [available[identifier] for identifier in diagnostic_ids]
        role = "tiny training-capture representation diagnostic"
    else:
        indices = list(range(len(pages)))
        role = "geometry-only representation training; no RGB scanner qualification"

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("The requested CUDA geometry-training runtime is unavailable")

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed + 1)
    model_options = {
        "grid_hw": tuple(grid_hw),
        "dimensions": dimensions,
        "codes": codes,
        "levels": levels,
    }
    model = GeometryCodeAutoencoder(**model_options).to(device)
    initial_state_hash = _tensor_state_hash(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.99), weight_decay=1e-4
    )
    selected_ids = sorted(pages.entries[index]["id"] for index in indices)
    config = {
        "schema": SCHEMA,
        "manifest_sha256": manifest_sha256,
        "mode": mode,
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "learning_rate": learning_rate,
        "save_every": save_every,
        "model_options": model_options,
        "source_sha256": _source_hashes(),
        "training_ids": selected_ids,
        "validation_ids": pages.validation_ids,
        "torch_version": str(torch.__version__),
        "source_frame_hw": pages.source_hw,
        "augmentation": {
            "source_quarter_turns": True,
            "additional_rotation_radians": [-0.12, 0.12],
            "axis_scales": [0.65, 1.02],
            "translation_frame_fraction": [-0.04, 0.04],
            "physical_paper_shapes_generated": False,
        },
    }
    identity = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    start_step = 0
    prior_seconds = 0.0
    seen = Counter()
    devices = []
    previous_events = []

    if resume:
        checkpoint = torch.load(
            output / "latest.pt", map_location=device, weights_only=True
        )

        if (
            checkpoint["schema"] != SCHEMA
            or checkpoint["identity"] != identity
            or checkpoint["completed"]
            or not 0 <= checkpoint["step"] < steps
        ):
            raise ValueError(
                "Only an identical unfinished geometry-code trial can resume"
            )

        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        _restore_rng(checkpoint["rng"], rng, device)
        start_step = checkpoint["step"]
        prior_seconds = checkpoint["wall_seconds"]
        seen.update(checkpoint["seen_ids"])
        devices = list(checkpoint["devices"])
        previous_events = list(checkpoint["events"])
        initial_state_hash = checkpoint["initial_encoder_decoder_sha256"]
    else:
        if output.exists():
            raise FileExistsError(
                "A new geometry-code trial requires a fresh output directory"
            )

        output.mkdir(parents=True)
        _write_json(output / "configuration.json", {**config, "identity": identity})

    actual_device = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    )

    if actual_device not in devices:
        devices.append(actual_device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    events = previous_events
    source_at_start = _source_hashes()
    final_metrics = None

    for step in range(start_step + 1, steps + 1):
        selected = rng.integers(0, len(indices), size=batch_size).tolist()
        selected = [indices[index] for index in selected]
        batch = pages.batch(selected, rng=rng, augment=True)
        geometry = batch["geometry"].to(device)
        aspect = batch["log_aspect"].to(device)
        prediction = model(geometry, aspect, quantized=mode == "rvq")
        losses = geometry_code_loss(prediction, geometry, aspect)

        if not torch.isfinite(losses["loss"]):
            raise ValueError(
                "Geometry representation optimization produced a non-finite loss"
            )

        fraction = (step - 1) / max(steps - 1, 1)
        rate = learning_rate * (0.1 + 0.9 * (1 + math.cos(math.pi * fraction)) / 2)

        for group in optimizer.param_groups:
            group["lr"] = rate

        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if not torch.isfinite(gradient_norm):
            raise ValueError(
                "Geometry representation optimization produced non-finite gradients"
            )

        optimizer.step()
        seen.update(batch["identifiers"])

        if step == 1 or step % 100 == 0 or step == steps:
            final_metrics = {
                "step": step,
                "learning_rate": rate,
                **{name: float(value.detach()) for name, value in losses.items()},
                "code_perplexity": prediction["perplexity"].cpu().tolist(),
                "labels_seen": sum(seen.values()),
                "unique_training_ids_seen": len(seen),
            }
            events.append(final_metrics)

            with (output / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(final_metrics, sort_keys=True) + "\n")

        if step % save_every == 0 or step == steps:
            if _source_hashes() != source_at_start:
                raise ValueError(
                    "Frozen geometry-representation source changed during training"
                )

            checkpoint = {
                "schema": SCHEMA,
                "identity": identity,
                "config": config,
                "completed": step == steps,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": _rng_state(rng, device),
                "seen_ids": dict(seen),
                "devices": devices,
                "events": events,
                "wall_seconds": prior_seconds + perf_counter() - started,
                "initial_encoder_decoder_sha256": initial_state_hash,
            }
            _atomic_torch_save(output / "latest.pt", checkpoint)

            if step == steps:
                _atomic_torch_save(output / "final.pt", checkpoint)

    resources = {
        "devices": devices,
        "wall_seconds": prior_seconds + perf_counter() - started,
        "peak_process_ram_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
    }
    summary = {
        "schema": SCHEMA,
        "role": role,
        "identity": identity,
        "config": config,
        "completed_steps": steps,
        "labels_seen": sum(seen.values()),
        "unique_training_ids_seen": len(seen),
        "training_ids_seen": sorted(seen),
        "training_source_counts": source_counts,
        "train_validation_id_overlap": 0,
        "initialization": "all encoder, decoder and codebook components trained from scratch",
        "initial_encoder_decoder_sha256": initial_state_hash,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "final_checkpoint_sha256": file_hash(output / "final.pt"),
        "final_metrics": final_metrics,
        "resources": resources,
        "numerical_determinism": "seeded data and saved RNG state; GPU reductions may differ",
        "qualifying_scanner_result": False,
        "geometry_labels_are_representation_inputs": True,
    }
    _write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("continuous", "rvq"), required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7523)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grid-rows", type=int, default=177)
    parser.add_argument("--grid-columns", type=int, default=121)
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--codes", type=int, default=1024)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--diagnostic-id", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    options = vars(args)
    options["grid_hw"] = (options.pop("grid_rows"), options.pop("grid_columns"))
    options["diagnostic_ids"] = tuple(options.pop("diagnostic_id"))
    summary = train_geometry_codes(**options)
    print(
        json.dumps(
            {
                name: summary[name]
                for name in (
                    "identity",
                    "completed_steps",
                    "resources",
                    "qualifying_scanner_result",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
