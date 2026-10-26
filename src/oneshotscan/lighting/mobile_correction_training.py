"""Train the bounded-cost fifth stage using the existing UVDoc split."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from oneshotscan.data.io import write_json
from oneshotscan.lighting.lighting_stages_training import (
    CORRECTION_WORK_HW,
    GeometryLightingPairs,
    _correction_forward,
    _metadata,
    _setup,
)
from oneshotscan.lighting.mobile_correction import (
    MobileCorrectionNet,
    save_mobile_checkpoint,
)
from oneshotscan.lighting.spherical_lighting import load_sh_checkpoint


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(model, sh, dataset):
    previous = model.training
    model.eval()
    totals = {}
    count = 0

    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=2):
            size = len(batch["image"])
            _, measured = _correction_forward(model, sh, batch, "cuda")
            count += size

            for key, value in measured.items():
                totals[key] = totals.get(key, 0.0) + size * value

    model.train(previous)
    return {key: value / max(count, 1) for key, value in totals.items()}


def rotate_batch(batch, turns):
    """Rotate spatial fields together; SH normals stay in their material frame."""
    if turns == 0:
        return batch

    return {
        key: (
            torch.rot90(value, turns, (-2, -1))
            if isinstance(value, torch.Tensor) and value.ndim >= 3
            else value
        )
        for key, value in batch.items()
    }


def train(manifest, annotations, output, sh_checkpoint, *, steps=6000, seed=193):
    output = _setup(output, steps, seed)
    training = GeometryLightingPairs(
        manifest, annotations, "train", output_hw=CORRECTION_WORK_HW, seed=seed
    )
    validation = GeometryLightingPairs(
        manifest, annotations, "validation", output_hw=CORRECTION_WORK_HW, seed=seed
    )
    sh, sh_metadata = load_sh_checkpoint(sh_checkpoint)

    if sh_metadata.get("training_sources") != ["uvdoc-raw"]:
        raise ValueError("The frozen SH predictor needs UVDoc-only provenance")

    train_ids = {entry["geometry_id"] for entry in training.pairs.entries}
    validation_ids = {entry["geometry_id"] for entry in validation.pairs.entries}

    if not train_ids or not validation_ids or train_ids & validation_ids:
        raise ValueError("Correction development requires disjoint nonempty splits")

    model = MobileCorrectionNet().cuda()
    sh.cuda().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00005
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        training, batch_size=4, shuffle=True, generator=generator, num_workers=0
    )
    iterator = iter(loader)
    augmentation_rng = torch.Generator().manual_seed(seed + 1)
    metadata = _metadata(training, manifest, steps, seed, "5-mobile-geometry-SH-field")
    metadata.update(
        config=asdict(model.config),
        sh_checkpoint_sha256=digest(sh_checkpoint),
        validation_geometries=sorted(validation_ids),
        selection="validation balanced texture error; same loss as the full-resolution baseline",
        output_hw=list(CORRECTION_WORK_HW),
        augmentation="joint spatial quarter-turns; material-frame normal components unchanged",
        source_sha256={
            name: digest(Path(__file__).with_name(name))
            for name in (
                "mobile_correction.py",
                "mobile_correction_training.py",
                "lighting_stages_training.py",
                "illumination_shadow_data.py",
                "illumination_shadow.py",
                "spherical_lighting.py",
            )
        },
    )
    write_json(output / "configuration.json", metadata)
    initial = evaluate(model, sh, validation)
    write_json(output / "initial-validation.json", initial)
    best = float("inf")
    best_validation = None
    started = time.perf_counter()

    with (output / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            turns = int(torch.randint(4, (), generator=augmentation_rng))
            batch = rotate_batch(batch, turns)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = _correction_forward(model, sh, batch, "cuda")

            if not torch.isfinite(loss):
                raise FloatingPointError("Mobile correction loss is nonfinite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, **metrics}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % 1000 == 0 or step == steps:
                measured = evaluate(model, sh, validation)
                write_json(output / f"validation-{step}.json", measured)
                print(json.dumps({"step": step, "validation": measured}), flush=True)

                if measured["balanced_texture"] < best:
                    best = measured["balanced_texture"]
                    best_validation = {"step": step, **measured}
                    save_mobile_checkpoint(
                        output / "best.pt",
                        model,
                        {**metadata, "step": step, "validation": measured},
                    )

    save_mobile_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
    report = {
        **metadata,
        "initial_validation": initial,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sh-checkpoint", required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=193)
    arguments = parser.parse_args()
    print(json.dumps(train(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
