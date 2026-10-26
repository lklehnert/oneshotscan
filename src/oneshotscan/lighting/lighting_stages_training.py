"""UVDoc-only training for diffuse SH and geometry-conditioned correction."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from oneshotscan.geometry.compact_grid import canonical_shape
from oneshotscan.lighting.conditioned_illumination import (
    ConditionedCorrectionNet,
    save_conditioned_checkpoint,
)
from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination import srgb_to_linear
from oneshotscan.lighting.illumination_paper import load_paper_checkpoint
from oneshotscan.lighting.illumination_shadow import (
    corrected_shadow_pixels,
    shadow_field_loss,
    shadow_prior,
)
from oneshotscan.lighting.illumination_shadow_data import ShadowPairs, shadow_regions
from oneshotscan.lighting.spherical_lighting import (
    SphericalLightingNet,
    fit_reference_coefficients,
    geometry_context,
    lighting_loss,
    load_sh_checkpoint,
    save_sh_checkpoint,
)


SH_WORK_HW = (160, 112)
CORRECTION_WORK_HW = (640, 448)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GeometryLightingPairs(Dataset):
    def __init__(self, manifest, annotations, split, *, output_hw, seed=151):
        self.pairs = ShadowPairs(manifest, split, seed=seed)
        self.output_hw = output_hw
        self.geometry = []
        root = Path(annotations).resolve()

        for entry in self.pairs.entries:
            path = (root / (entry["id"] + ".npz")).resolve()

            if not path.is_relative_to(root):
                raise ValueError(
                    "Geometry annotations must remain inside their dataset root"
                )

            with np.load(path, allow_pickle=False) as arrays:
                xyz = canonical_shape(arrays["xyz"])
                xy = arrays["xy"]

            context, _ = geometry_context({"xy": xy, "shape_canonical": xyz}, output_hw)
            self.geometry.append(torch.from_numpy(context.transpose(2, 0, 1).copy()))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image, target, valid, blank, domain = self.pairs.pair(index)
        image = np.clip(
            cv2.resize(image, self.output_hw[::-1], interpolation=cv2.INTER_AREA), 0, 1
        )
        target = np.clip(
            cv2.resize(target, self.output_hw[::-1], interpolation=cv2.INTER_AREA), 0, 1
        )
        valid = cv2.resize(
            valid.astype(np.uint8),
            self.output_hw[::-1],
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        blank = np.clip(
            cv2.resize(blank, self.output_hw[::-1], interpolation=cv2.INTER_AREA), 0, 1
        )
        regions = shadow_regions(target, valid, blank)

        if domain == "encoded":
            encoded_field = np.clip(0.97 * image / np.maximum(target, 1e-4), 0, 1)
            field = srgb_to_linear(encoded_field)
        else:
            white_linear = float(srgb_to_linear(np.array([[0.97]], np.float32))[0, 0])
            field = np.clip(
                white_linear
                * srgb_to_linear(image)
                / np.maximum(srgb_to_linear(target), 1e-4),
                0,
                1,
            )

        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1).copy()),
            "target": torch.from_numpy(target.transpose(2, 0, 1).copy()),
            "linear_field": torch.from_numpy(field.transpose(2, 0, 1).copy()),
            "valid": torch.from_numpy(valid),
            "paper": torch.from_numpy(regions["paper"]),
            "boundary": torch.from_numpy(regions["shadow_boundary"]),
            "geometry": self.geometry[index],
        }


def _metadata(dataset, manifest, steps, seed, stage):
    return {
        "training_sources": ["uvdoc-raw"],
        "manifest_sha256": digest(manifest),
        "stage": stage,
        "steps": steps,
        "seed": seed,
        "train_geometries": [item["geometry_id"] for item in dataset.pairs.entries],
        "geometry_supervision": "UVDoc reference shape; reference never used at inference",
        "shape_generalization_limit": "training reference normals differ from predicted normals",
        "device_name": torch.cuda.get_device_name(),
        "source_sha256": {
            path.name: digest(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("spherical_lighting.py"),
                Path(__file__).with_name("conditioned_illumination.py"),
            )
        },
    }


def _setup(output, steps, seed):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError(
            "Lighting-stage training requires a fresh output directory"
        )

    if steps < 1 or not torch.cuda.is_available():
        raise ValueError("Lighting-stage training requires positive steps and CUDA")

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True)
    return output


def _sh_forward(model, batch, device):
    image = batch["image"].to(device)
    normals = batch["geometry"][:, :3].to(device)
    valid = batch["valid"].to(device)
    target = batch["linear_field"].to(device)
    coefficients = model(image, normals, valid[:, None].float())

    with torch.no_grad():
        reference = fit_reference_coefficients(target, normals, valid)

    return lighting_loss(model, coefficients, reference, normals, target, valid)


def evaluate_sh(model, dataset, device="cuda"):
    previous = model.training
    model.eval()
    records = []

    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=8):
            _, metrics = _sh_forward(model, batch, device)
            records.append(metrics)

    model.train(previous)
    return {key: float(np.mean([item[key] for item in records])) for key in records[0]}


def train_sh(manifest, annotations, output, *, steps=3000, seed=151):
    output = _setup(output, steps, seed)
    training = GeometryLightingPairs(
        manifest, annotations, "train", output_hw=SH_WORK_HW, seed=seed
    )
    validation = GeometryLightingPairs(
        manifest, annotations, "validation", output_hw=SH_WORK_HW, seed=seed
    )
    model = SphericalLightingNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00005
    )
    loader = DataLoader(
        training,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    metadata = _metadata(training, manifest, steps, seed, "4-diffuse-SH")
    metadata["validation_geometries"] = [
        item["geometry_id"] for item in validation.pairs.entries
    ]
    metadata["selection"] = "validation diffuse-field MAE, with reference normals"
    write_json(output / "configuration.json", metadata)
    best = float("inf")
    best_validation = None
    started = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = _sh_forward(model, batch, "cuda")

            if not torch.isfinite(loss):
                raise FloatingPointError("SH predictor loss is nonfinite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, "loss": float(loss.detach()), **metrics}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % 500 == 0 or step == steps:
                measured = evaluate_sh(model, validation)
                write_json(output / f"validation-{step}.json", measured)

                if measured["diffuse_field_mae"] < best:
                    best = measured["diffuse_field_mae"]
                    best_validation = {"step": step, **measured}
                    save_sh_checkpoint(
                        output / "best.pt",
                        model,
                        {**metadata, "step": step, "validation": measured},
                    )

    save_sh_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
    report = {
        **metadata,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def _correction_forward(model, sh, batch, device):
    image = batch["image"].to(device)
    valid = batch["valid"].to(device)
    geometry = batch["geometry"].to(device)

    with torch.no_grad():
        prior, support = shadow_prior(image, valid)
        coefficients = sh(image, geometry[:, :3], valid[:, None].float())

    field = model(image, prior, support, geometry, coefficients)
    target = batch["target"].to(device)
    loss, metrics = shadow_field_loss(
        field,
        image,
        target,
        valid,
        batch["paper"].to(device),
        batch["boundary"].to(device),
        model.config,
    )
    corrected, _ = corrected_shadow_pixels(image, field, model.config)
    weight = valid[:, None].to(image.dtype)
    metrics["corrected_mae"] = float(
        ((corrected - target).abs() * weight).sum().detach()
        / (3 * weight.sum()).clamp_min(1)
    )
    return loss, metrics


def train_correction(
    manifest,
    annotations,
    output,
    sh_checkpoint,
    paper_checkpoint,
    *,
    steps=2000,
    seed=157,
):
    output = _setup(output, steps, seed)
    training = GeometryLightingPairs(
        manifest, annotations, "train", output_hw=CORRECTION_WORK_HW, seed=seed
    )
    validation = GeometryLightingPairs(
        manifest, annotations, "validation", output_hw=CORRECTION_WORK_HW, seed=seed
    )
    paper, paper_metadata = load_paper_checkpoint(paper_checkpoint)
    sh, sh_metadata = load_sh_checkpoint(sh_checkpoint)

    if any(
        item.get("training_sources") != ["uvdoc-raw"]
        for item in (paper_metadata, sh_metadata)
    ):
        raise ValueError("Conditioning initializers need UVDoc-only provenance")

    model = ConditionedCorrectionNet(paper).cuda()
    sh.cuda().eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0005
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.000025
    )
    loader = DataLoader(
        training,
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    metadata = _metadata(training, manifest, steps, seed, "5-geometry-SH-correction")
    metadata.update(
        sh_checkpoint_sha256=digest(sh_checkpoint),
        paper_checkpoint_sha256=digest(paper_checkpoint),
        validation_geometries=[
            item["geometry_id"] for item in validation.pairs.entries
        ],
        selection="validation balanced texture error",
    )
    write_json(output / "configuration.json", metadata)
    best = float("inf")
    best_validation = None
    started = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = _correction_forward(model, sh, batch, "cuda")

            if not torch.isfinite(loss):
                raise FloatingPointError("Conditioned correction loss is nonfinite")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 5
            )
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, **metrics}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % 500 == 0 or step == steps:
                model.eval()
                records = []

                with torch.no_grad():
                    for batch in DataLoader(validation, batch_size=2):
                        _, measured = _correction_forward(model, sh, batch, "cuda")
                        records.append(measured)

                measured = {
                    key: float(np.mean([item[key] for item in records]))
                    for key in records[0]
                }
                write_json(output / f"validation-{step}.json", measured)

                if measured["balanced_texture"] < best:
                    best = measured["balanced_texture"]
                    best_validation = {"step": step, **measured}
                    save_conditioned_checkpoint(
                        output / "best.pt",
                        model,
                        {**metadata, "step": step, "validation": measured},
                    )

    save_conditioned_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
    report = {
        **metadata,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - started,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sh", "correction"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--sh-checkpoint")
    parser.add_argument("--paper-checkpoint")
    arguments = parser.parse_args()

    if arguments.stage == "sh":
        report = train_sh(
            arguments.manifest,
            arguments.annotations,
            arguments.output,
            steps=arguments.steps or 3000,
        )
    else:
        if not arguments.sh_checkpoint or not arguments.paper_checkpoint:
            parser.error(
                "Correction training needs SH and paper initializer checkpoints"
            )

        report = train_correction(
            arguments.manifest,
            arguments.annotations,
            arguments.output,
            arguments.sh_checkpoint,
            arguments.paper_checkpoint,
            steps=arguments.steps or 2000,
        )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
