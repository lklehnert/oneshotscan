"""Measure coordinate learnability on fixed training captures.

This diagnostic uses the cached composition frame. Its scores do not qualify
native-photo accuracy, and its selected training captures never enter validation.
"""

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.foreground import ForegroundPages, collate_foregrounds
from oneshotscan.geometry.map_training import (
    coordinate_targets,
    create_geometry_model,
    mapping_loss,
)


def balanced_training_indices(entries, *, per_source=4, seed=913):
    """Select reproducible training-only captures from both permitted datasets."""
    if type(per_source) is not int or per_source < 1:
        raise ValueError("Each source needs a positive capture count")

    groups = defaultdict(list)

    for index, entry in enumerate(entries):
        if entry["split"] != "train":
            raise ValueError("Fit probes must never select validation captures")

        groups[entry["source_dataset"]].append(index)

    if set(groups) != {"doc3d", "uvdoc-raw"}:
        raise ValueError("Fit probes require both Doc3D and UVDoc training data")

    generator = np.random.default_rng(seed)
    selected = []

    for source in sorted(groups):
        candidates = sorted(groups[source], key=lambda index: entries[index]["id"])

        if len(candidates) < per_source:
            raise ValueError("Insufficient training captures for a balanced probe")

        chosen = generator.choice(candidates, size=per_source, replace=False)
        selected.extend(int(index) for index in chosen)

    return selected


def source_coordinate_errors(predicted, target, unit_to_photo):
    """Return per-point Euclidean errors in the supplied composition pixels."""
    if predicted.shape != target.shape or predicted.shape[1] != 2:
        raise ValueError("Coordinate fields must have matching B2HW shapes")

    if unit_to_photo.shape != (predicted.shape[0], 3, 3):
        raise ValueError("Each coordinate field needs a 3 by 3 source transform")

    points = []

    for field in (predicted, target):
        homogeneous = torch.cat((field, torch.ones_like(field[:, :1])), dim=1)
        transformed = torch.einsum("bij,bjhw->bihw", unit_to_photo, homogeneous)
        denominator = transformed[:, 2:]

        if not bool(torch.isfinite(transformed).all()) or bool(
            (denominator.abs() < 1e-8).any()
        ):
            raise ValueError("Coordinates cross an invalid source transform")

        points.append(transformed[:, :2] / denominator)

    return torch.linalg.vector_norm(points[0] - points[1], dim=1)


def error_statistics(errors):
    values = errors.detach().cpu().numpy().astype(np.float64).ravel()

    if not values.size or not np.isfinite(values).all():
        raise ValueError("A fit probe needs finite errors at every target point")

    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def train_fixed_captures(model, batch, *, objective, steps, output):
    if objective not in {"standard", "coordinates"}:
        raise ValueError("Unknown learnability objective")

    model.cuda().train()
    tensors = {
        name: value.cuda() if torch.is_tensor(value) else value
        for name, value in batch.items()
    }
    target, _, _ = coordinate_targets(tensors, model.config.grid_hw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=0.000003
    )
    selected = np.random.default_rng(1913)
    initial_errors = None
    started = time.perf_counter()

    with (output / f"{objective}.jsonl").open("x") as stream:
        for step in range(1, steps + 1):
            indices = torch.as_tensor(
                selected.choice(len(tensors["image"]), size=4, replace=False),
                device="cuda",
            )
            subset = {
                name: value[indices] if torch.is_tensor(value) else value
                for name, value in tensors.items()
            }
            optimizer.zero_grad(set_to_none=True)
            prediction = model.training_predictions(subset["image"], subset["mask"])

            if objective == "standard":
                loss, _ = mapping_loss(prediction, subset, topology_weight=0.5)
            else:
                distances = source_coordinate_errors(
                    prediction[-1][:, :2], target[indices], subset["unit_to_photo"]
                )
                loss = F.smooth_l1_loss(distances, torch.zeros_like(distances))

            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite fit-probe objective")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0 or step == steps:
                model.eval()

                with torch.no_grad():
                    fields = []

                    for offset in range(0, len(target), 4):
                        xy, _ = model(
                            tensors["image"][offset : offset + 4],
                            tensors["mask"][offset : offset + 4],
                        )
                        fields.append(xy)

                    predicted = torch.cat(fields)
                    errors = source_coordinate_errors(
                        predicted, target, tensors["unit_to_photo"]
                    )
                    statistics = error_statistics(errors)

                if initial_errors is None:
                    initial_errors = statistics

                stream.write(json.dumps({"step": step, "errors": statistics}) + "\n")
                stream.flush()
                model.train()

    np.savez_compressed(
        output / f"{objective}-final.npz",
        predicted_unit_xy=predicted.detach().cpu().numpy(),
        target_unit_xy=target.detach().cpu().numpy(),
        source_errors=errors.detach().cpu().numpy(),
        unit_to_photo=tensors["unit_to_photo"].cpu().numpy(),
    )

    return {
        "after_first_step": initial_errors,
        "final": statistics,
        "steps": steps,
        "duration_seconds": time.perf_counter() - started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def run_probe(manifest, boundary, output, *, steps=2500):
    if type(steps) is not int or steps < 1:
        raise ValueError("Fit-probe steps must be positive")

    output = Path(output)

    if output.exists():
        raise FileExistsError("A fit probe needs a fresh output directory")

    if not torch.cuda.is_available():
        raise RuntimeError("The requested fit probe requires a CUDA GPU")

    torch.manual_seed(743)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    pages = ForegroundPages(
        manifest,
        "train",
        input_size=512,
        boundary_checkpoint=boundary,
        boundary_device="cpu",
        seed=743,
        isotropic_augmentation=True,
    )
    indices = balanced_training_indices(pages.pages.entries)
    batch, rejected = collate_foregrounds([pages[index] for index in indices])

    if rejected:
        raise RuntimeError(f"Selected fit-probe captures were rejected: {rejected}")

    output.mkdir(parents=True)
    metadata = {
        "schema": "oneshotscan-fixed-training-fit-probe-v1",
        "capture_ids": batch["id"],
        "capture_sources": batch["source_dataset"],
        "photo_hw": batch["photo_hw"].tolist(),
        "frame": "cached RGB composition pixels; not native qualification",
        "qualifies_end_to_end_target": False,
        "validation_captures_used": 0,
        "composition_augmentation": "one fixed draw per selected training capture",
        "input_contract": "ordinary RGB and its RGB-predicted foreground mask",
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "boundary_sha256": hashlib.sha256(Path(boundary).read_bytes()).hexdigest(),
        "steps_per_objective": steps,
        "initialization": "identical random weights; no learned coarse checkpoint",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))

    model = create_geometry_model(
        "unet",
        input_size=512,
        dense_channels=48,
        attention_layers=4,
        attention_position="xy",
        coordinate_channels=True,
    )
    initial_state = copy.deepcopy(model.state_dict())
    methods = {}

    for objective in ("standard", "coordinates"):
        model.cpu().load_state_dict(initial_state)
        torch.cuda.reset_peak_memory_stats()
        methods[objective] = train_fixed_captures(
            model, batch, objective=objective, steps=steps, output=output
        )
        methods[objective][
            "cuda_peak_allocated_bytes"
        ] = torch.cuda.max_memory_allocated()
        model.cpu()
        torch.cuda.empty_cache()

    report = {**metadata, "methods": methods}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--boundary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    arguments = parser.parse_args()
    report = run_probe(**vars(arguments))
    print(json.dumps(report["methods"], indent=2))


if __name__ == "__main__":
    main()
