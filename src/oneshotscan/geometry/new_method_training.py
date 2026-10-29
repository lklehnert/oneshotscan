"""From-scratch, recoverable training for geometry flow and distortion scoring."""

import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from oneshotscan.data.capture_rgb import CaptureRGBPages
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.data.training_state import (
    BatchOrder,
    experiment_identity,
    restore_progress,
    save_progress,
)
from oneshotscan.geometry.distortion_energy import (
    PatchDistortionEnergy,
    patch_material_grid,
    random_patch_distortions,
    ranking_loss,
    sampled_patches,
)
from oneshotscan.geometry.flow_matching import (
    GeometryFlow,
    conditional_path,
    geometry_noise,
    matching_loss,
)
from oneshotscan.geometry.new_method_data import geometry_training_batch


METHODS = ("geometry-flow", "distortion-energy")


def flow_training_loss(model, batch, generator):
    noise, noise_aspect = geometry_noise(
        len(batch.photo),
        batch.xy.shape[-2:],
        device=batch.photo.device,
        dtype=batch.photo.dtype,
        generator=generator,
    )
    time = torch.rand(
        (len(batch.photo),),
        device=batch.photo.device,
        dtype=batch.photo.dtype,
        generator=generator,
    )
    state, aspect, velocity, aspect_velocity = conditional_path(
        batch.xy, batch.log_aspect, noise, noise_aspect, time
    )
    predicted, predicted_aspect = model(batch.photo, state, aspect, time)
    return matching_loss(predicted, predicted_aspect, velocity, aspect_velocity)


def energy_training_loss(model, batch, generator, *, patches=12):
    count = len(batch.photo)
    device = batch.photo.device
    dtype = batch.photo.dtype
    centers = 0.2 + 0.6 * torch.rand(
        (count, patches, 2), device=device, dtype=dtype, generator=generator
    )
    identity = torch.eye(2, device=device, dtype=dtype)[None, None].expand(
        count, patches, -1, -1
    )
    affine, quadratic, magnitude = random_patch_distortions(
        count, patches, device=device, dtype=dtype, generator=generator
    )
    positive_grid = patch_material_grid(centers, identity)
    negative_grid = patch_material_grid(centers, affine, quadratic=quadratic)
    positive, positive_support = sampled_patches(batch.photo, batch.xy, positive_grid)
    negative, negative_support = sampled_patches(batch.photo, batch.xy, negative_grid)
    support = positive_support.float().mean(dim=(-2, -1)) >= 0.995
    support &= negative_support.float().mean(dim=(-2, -1)) >= 0.995
    support &= positive.std(dim=(-3, -2, -1)) >= 0.025

    if not support.any():
        return None

    candidates = torch.cat((positive.flatten(0, 1), negative.flatten(0, 1)), dim=0)
    scores = model(candidates)
    positive_scores, negative_scores = scores.chunk(2)
    loss, metrics = ranking_loss(
        positive_scores.reshape(count, patches),
        negative_scores.reshape(count, patches),
        magnitude,
        support,
    )
    metrics["supported_patch_fraction"] = support.float().mean()
    return loss, metrics


def _atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, payload)
    temporary.replace(path)


def _model(method):
    if method == "geometry-flow":
        return GeometryFlow()

    if method == "distortion-energy":
        return PatchDistortionEnergy()

    raise ValueError("Unknown fresh-method training mechanism")


def train_new_method(
    manifest,
    native_rgb_root,
    output,
    *,
    method,
    steps=25000,
    batch_size=4,
    input_size=640,
    learning_rate=0.0002,
    seed=5933,
    device="cuda",
    resume=False,
    patch_count=12,
):
    if (
        method not in METHODS
        or type(steps) is not int
        or steps < 1
        or type(batch_size) is not int
        or batch_size < 1
        or type(input_size) is not int
        or not 32 <= input_size <= 1024
        or type(patch_count) is not int
        or patch_count < 1
        or not 0 < learning_rate < 0.01
    ):
        raise ValueError("Invalid fresh-method training configuration")

    manifest, output = Path(manifest), Path(output)

    if output.exists() and not resume:
        raise FileExistsError("A new trial requires a fresh output directory")

    if resume and (output / "summary.json").is_file():
        completed = json.loads((output / "summary.json").read_text())

        if (
            completed.get("optimizer_steps") == steps
            and (output / "final.pt").is_file()
        ):
            raise FileExistsError(
                "This training trial already completed its final step"
            )

    if resume and not (output / "latest.pt").is_file():
        raise FileNotFoundError(
            "Resume requires this trial's exact recovery checkpoint"
        )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "The requested training trial requires an available CUDA GPU"
        )

    torch.manual_seed(seed)
    pages = CaptureRGBPages(manifest, "train", native_rgb_root, seed=seed + 1)
    sources = Counter(entry["source_dataset"] for entry in pages.entries)

    if not set(sources) <= {"doc3d", "uvdoc", "uvdoc-raw"}:
        raise ValueError("Training sources must remain Doc3D and UVDoc")

    model = _model(method).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.0001
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=learning_rate / 40
    )
    order = BatchOrder(len(pages), batch_size, seed + 2)
    generator = torch.Generator(device=device).manual_seed(seed + 3)
    package = Path(__file__).resolve().parents[1]
    source_hashes = {
        str(path.relative_to(package)): file_hash(path)
        for path in sorted(package.rglob("*.py"))
    }
    metadata = {
        "schema": "oneshotscan-fresh-geometry-training-v1",
        "method": method,
        "model_config": model.config,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "all_parameters_trainable": all(
            parameter.requires_grad for parameter in model.parameters()
        ),
        "initialization": "from scratch; no pretrained or coarse weights",
        "manifest_sha256": file_hash(manifest),
        "training_captures": len(pages),
        "training_sources": dict(sources),
        "training_ids": [entry["id"] for entry in pages.entries],
        "physical_mesh_independence_verified": False,
        "steps": steps,
        "batch_size": batch_size,
        "input_size": input_size,
        "target_grid_hw": [177, 121],
        "coordinate_convention": "source pixel centers; align_corners=False normalized photo coordinates",
        "canonical_material_origin": "minimum input-photo corner x+y",
        "learning_rate": learning_rate,
        "weight_decay": 0.0001,
        "seed": seed,
        "device": device,
        "patch_count": patch_count,
        "source_sha256": source_hashes,
        "objective": (
            "conditional straight-path velocity MSE plus 0.1 log-aspect velocity MSE"
            if method == "geometry-flow"
            else "paired distortion ranking with a positive-score anchor"
        ),
        "checkpoint_selection": "predeclared final optimizer step; no development selection",
        "deterministic_cuda_kernels_required": False,
        "inference_inputs": ["ordinary unmarked RGB photograph"],
        "geometry_annotation_role": "training targets only; no inference labels",
    }
    summary = {
        "optimizer_steps": 0,
        "compositions_seen": 0,
        "unique_training_ids": [],
        "skipped_untextured_batches": 0,
        "loss_history": [],
        "training_wall_seconds": 0.0,
    }
    step = 0

    if resume:
        step, summary = restore_progress(
            output / "latest.pt",
            metadata=metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=pages.rng,
            query_generator=generator,
        )
    else:
        output.mkdir(parents=True)
        write_json(output / "metadata.json", metadata)

    seen = set(summary["unique_training_ids"])
    resumed_wall = summary["training_wall_seconds"]
    started = perf_counter()
    consecutive_rejections = 0
    model.train()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def checkpoint():
        summary["optimizer_steps"] = step
        summary["unique_training_ids"] = sorted(seen)
        summary["training_wall_seconds"] = resumed_wall + perf_counter() - started
        save_progress(
            output / "latest.pt",
            metadata=metadata,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            order=order,
            dataset_rng=pages.rng,
            step=step,
            summary=summary,
            query_generator=generator,
        )
        _atomic_json(output / "progress.json", summary)

    if step == 0:
        checkpoint()

    while step < steps:
        indices = order.next_indices()
        batch = geometry_training_batch(pages, indices, input_size=input_size).to(
            device
        )
        summary["compositions_seen"] += len(indices)
        seen.update(batch.identifiers)
        result = (
            flow_training_loss(model, batch, generator)
            if method == "geometry-flow"
            else energy_training_loss(model, batch, generator, patches=patch_count)
        )

        if result is None:
            consecutive_rejections += 1
            summary["skipped_untextured_batches"] += 1

            if consecutive_rejections >= 32:
                checkpoint()
                raise RuntimeError(
                    "No supported textured training pairs in 32 consecutive batches"
                )

            continue

        consecutive_rejections = 0
        loss, metrics = result

        if not torch.isfinite(loss):
            raise FloatingPointError("The fresh-method training loss became nonfinite")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("The fresh-method gradient became nonfinite")

        optimizer.step()
        scheduler.step()
        step += 1

        if step == 1 or step % 100 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                "gradient_norm": float(gradient_norm),
                **{key: float(value.detach()) for key, value in metrics.items()},
            }
            summary["loss_history"].append(record)
            print(json.dumps(record), flush=True)

        if step % 250 == 0 or step == steps:
            checkpoint()

    final_payload = {
        "schema": "oneshotscan-fresh-geometry-model-v1",
        "metadata": metadata,
        "identity": experiment_identity(metadata),
        "model": model.state_dict(),
        "step": step,
    }
    temporary = output / "final.pt.tmp"
    torch.save(final_payload, temporary)
    temporary.replace(output / "final.pt")
    resources = {
        "training_wall_seconds": summary["training_wall_seconds"],
        "peak_process_ram_bytes": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        ),
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
        ),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
    report = {
        "metadata": metadata,
        "identity": experiment_identity(metadata),
        **summary,
        "resources": resources,
        "final_checkpoint_sha256": file_hash(output / "final.pt"),
    }
    _atomic_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=5933)
    parser.add_argument("--patch-count", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    report = train_new_method(**vars(arguments))
    print(
        json.dumps(
            {
                "identity": report["identity"],
                "optimizer_steps": report["optimizer_steps"],
                "unique_training_captures": len(report["unique_training_ids"]),
                "final_checkpoint_sha256": report["final_checkpoint_sha256"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
