"""Fixed-training-page optimization controls, excluded from qualification."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.foreground import ForegroundPages, collate_foregrounds
from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import load_rgb_manifest
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.map_training import (
    cell_jacobians,
    coordinate_targets,
    mapping_loss,
)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_training_cases(manifest, subset_path, *, cases_per_source, seed):
    """Select before loading arrays; preserve paths relative to the source root."""
    manifest = Path(manifest)
    subset_path = Path(subset_path)

    if subset_path.resolve().parent != manifest.resolve().parent:
        raise ValueError("Training subset must share the source manifest root")

    if type(cases_per_source) is not int or cases_per_source < 1:
        raise ValueError("Cases per source must be a positive integer")

    payload = load_rgb_manifest(manifest)
    training = [entry for entry in payload["samples"] if entry["split"] == "train"]
    sources = sorted({entry["source_dataset"] for entry in training})
    rng = np.random.default_rng(seed)
    selected = []

    for source in sources:
        candidates = [entry for entry in training if entry["source_dataset"] == source]

        if len(candidates) < cases_per_source:
            raise ValueError("Insufficient training cases for a declared source")

        indices = sorted(rng.choice(len(candidates), cases_per_source, replace=False))
        selected.extend(candidates[index] for index in indices)

    if not selected:
        raise ValueError("Optimization control requires training cases")

    subset = {
        **payload,
        "samples": selected,
        "textures": [
            entry for entry in payload["textures"] if entry["split"] == "train"
        ],
        "training_sources": sources,
        "optimization_control": {
            "parent_sha256": file_hash(manifest),
            "seed": seed,
            "cases_per_source": cases_per_source,
            "scope": "fixed training inputs; cannot qualify scanner accuracy",
        },
    }

    with subset_path.open("x") as stream:
        json.dump(subset, stream, indent=2)
        stream.write("\n")

    return subset


def source_pixel_delta(prediction, batch):
    """Return exact affine-crop residuals in the prepared photo's pixel frame."""
    target, _, _ = coordinate_targets(batch, prediction.shape[-2:])
    matrix = batch["unit_to_photo"][:, :2, :2]
    return torch.einsum("bij,bjhw->bihw", matrix, prediction[:, :2] - target)


def objective_loss(stages, batch, objective):
    if objective == "mapping":
        return mapping_loss(stages, batch, topology_weight=0.5)[0]

    if objective == "point-mse":
        return source_pixel_delta(stages[-1], batch).square().sum(1).mean()

    raise ValueError("Unknown optimization-control objective")


@torch.no_grad()
def measure_fit(model, batch):
    model.eval()
    prediction = model.training_predictions(batch["image"], batch["mask"])[-1]
    errors = source_pixel_delta(prediction, batch).norm(dim=1)
    jacobians = cell_jacobians(prediction[:, :2])
    per_case = []

    for index, identifier in enumerate(batch["id"]):
        values = errors[index].detach().cpu().numpy().ravel()
        determinants = jacobians[index].detach().cpu()
        per_case.append(
            {
                "id": identifier,
                "source_dataset": batch["source_dataset"][index],
                "prepared_photo_px": distribution(values),
                "nonpositive_cell_corner_fraction": float(
                    (determinants <= 0).float().mean()
                ),
            }
        )

    return {
        "prepared_photo_px": distribution(errors.detach().cpu().numpy().ravel()),
        "nonpositive_cell_corner_fraction": float((jacobians <= 0).float().mean()),
        "per_case": per_case,
    }


def fit_one_objective(model, batch, *, objective, steps, learning_rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0)
    history = [{"step": 0, **measure_fit(model, batch)}]
    started = time.monotonic()

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        stages = model.training_predictions(batch["image"], batch["mask"])
        loss = objective_loss(stages, batch, objective)

        if not torch.isfinite(loss):
            raise ValueError("Nonfinite optimization-control loss")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if step % 100 == 0 or step == steps:
            metrics = {
                "step": step,
                "loss": float(loss.detach()),
                **measure_fit(model, batch),
            }
            history.append(metrics)
            print(
                json.dumps(
                    {
                        "objective": objective,
                        "step": step,
                        **metrics["prepared_photo_px"],
                    }
                ),
                flush=True,
            )

    return {
        "objective": objective,
        "history": history,
        "duration_seconds": time.monotonic() - started,
        "generalization_measured": False,
    }


def run_control(
    manifest,
    checkpoint,
    boundary,
    output,
    *,
    steps=500,
    cases_per_source=2,
    learning_rate=0.0001,
    seed=809,
    objectives=("mapping", "point-mse"),
):
    output = Path(output)
    manifest = Path(manifest)

    if output.exists():
        raise FileExistsError("Optimization-control output must be fresh")

    if (
        type(steps) is not int
        or steps < 1
        or not np.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("Optimization steps and learning rate must be positive")

    if (
        not objectives
        or len(set(objectives)) != len(objectives)
        or not set(objectives) <= {"mapping", "point-mse"}
    ):
        raise ValueError("Select distinct supported optimization objectives")

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model, _ = load_dense_checkpoint(checkpoint)
    model.requires_grad_(True)
    output.mkdir(parents=True)
    subset_path = manifest.parent / f"{output.name}-train-subset.json"
    subset = select_training_cases(
        manifest, subset_path, cases_per_source=cases_per_source, seed=seed
    )
    pages = ForegroundPages(
        subset_path,
        "train",
        input_size=model.config.input_size,
        seed=seed,
        boundary_checkpoint=boundary,
        isotropic_augmentation=True,
    )
    fixed, rejected = collate_foregrounds([pages[index] for index in range(len(pages))])

    if rejected or fixed is None:
        write_json(output / "preparation-rejections.json", {"rejected": rejected})
        raise ValueError("Fixed-case preparation rejected a selected training page")

    if any(entry["split"] != "train" for entry in subset["samples"]):
        raise ValueError("Optimization control must never train on validation pages")

    torch.save(fixed, output / "fixed-inputs.pt")
    input_hashes = {
        name: file_hash(path)
        for name, path in {
            "manifest": manifest,
            "checkpoint": checkpoint,
            "boundary": boundary,
            "subset": subset_path,
            "fixed_inputs": output / "fixed-inputs.pt",
        }.items()
    }
    write_json(
        output / "inputs.json",
        {
            "scope": "fixed training cases; diagnostic only",
            "sources": dict(
                Counter(entry["source_dataset"] for entry in subset["samples"])
            ),
            "selected_ids": fixed["id"],
            "input_hashes": input_hashes,
            "composition_frame_hw": list(pages.pages.input_hw),
            "network_input_size": model.config.input_size,
        },
    )
    del pages
    results = []

    for objective in objectives:
        torch.manual_seed(seed)
        model, _ = load_dense_checkpoint(checkpoint)
        model.requires_grad_(True)
        result = fit_one_objective(
            model, fixed, objective=objective, steps=steps, learning_rate=learning_rate
        )
        results.append(result)
        write_json(output / f"{objective}.json", result)
        del model

    report = {
        "schema": "oneshotscan-fixed-training-fit-v1",
        "scope": "optimization and capacity control on identical fixed training inputs",
        "qualifies_end_to_end_target": False,
        "metric_frame": "prepared photo pixels; this is not native-capture validation",
        "source_pixel_formula": "unit_to_photo[:2,:2] @ (predicted_xy - target_xy)",
        "generalization_measured": False,
        "validation_samples_used_for_training": 0,
        "steps_per_objective": steps,
        "seed": seed,
        "learning_rate": learning_rate,
        "input_hashes": input_hashes,
        "execution_source_sha256": file_hash(__file__),
        "results": results,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--boundary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--cases-per-source", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=809)
    parser.add_argument(
        "--objective",
        dest="objectives",
        action="append",
        choices=("mapping", "point-mse"),
    )
    arguments = vars(parser.parse_args())

    if arguments["objectives"] is None:
        arguments["objectives"] = ("mapping", "point-mse")

    run_control(**arguments)


if __name__ == "__main__":
    main()
