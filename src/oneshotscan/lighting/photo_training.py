"""Train raw-photo lighting and field correction on predicted upstream inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.lighting.experiment import device_batch, train_experiment
from oneshotscan.lighting.illumination_shadow import (
    corrected_shadow_pixels,
    shadow_field_loss,
    shadow_prior,
)
from oneshotscan.lighting.illumination_shadow_data import shadow_metrics
from oneshotscan.lighting.mobile_correction import load_mobile_checkpoint
from oneshotscan.lighting.paired_data import PredictedLightingPairs, validation_batches
from oneshotscan.lighting.raw_sh import RawRGBLightingNet, load_raw_sh_checkpoint
from oneshotscan.lighting.roi_correction import ROICorrectionNet
from oneshotscan.lighting.spherical_lighting import (
    fit_reference_coefficients,
    render_irradiance,
)


REGIONS = ("all", "ink", "colored_ink", "shadow_paper", "shadow_boundary")


def masked_mean(value, valid):
    weight = valid[:, None].to(value.dtype)
    return (value * weight).sum() / (value.shape[1] * weight.sum()).clamp_min(1)


def sh_forward(model, batch):
    coefficients = model(batch["original_rgb"])
    normals = batch["geometry"][:, :3]
    valid = batch["valid"]
    target = batch["illumination_linear"]

    with torch.no_grad():
        reference = fit_reference_coefficients(target, normals, valid)
        representable = render_irradiance(reference, normals).clamp(0.005, 1.5)

    field = model.field(coefficients, normals)
    diffuse = masked_mean((field - representable).abs(), valid)
    coefficients_loss = F.smooth_l1_loss(coefficients, reference, beta=0.1)
    observed = masked_mean((field - target).abs(), valid)
    loss = diffuse + 0.05 * coefficients_loss + 0.1 * observed
    return {
        "loss": loss,
        "diffuse_field_mae": diffuse,
        "reference_coefficient_loss": coefficients_loss,
        "observed_field_mae": observed,
    }


def correction_fields(model, sh, batch, *, ablation=None):
    if ablation not in (None, "sh", "roi", "geometry"):
        raise ValueError("Unknown lighting-conditioning ablation")

    with torch.no_grad():
        prior, support = shadow_prior(batch["image"], batch["scan_valid"])
        coefficients = sh(batch["original_rgb"])

    if ablation == "sh":
        coefficients = coefficients.clone()
        coefficients[:, :, 1:] = 0

    roi = batch["roi"]
    geometry = batch["geometry"]

    if ablation == "roi":
        roi = batch["scan_valid"][:, None].to(roi.dtype)

    if ablation == "geometry":
        geometry = geometry.clone()
        geometry[:, :7] = 0
        geometry[:, 2] = 1

    return model(batch["image"], prior, support, geometry, coefficients, roi)


def correction_forward(model, sh, batch):
    field = correction_fields(model, sh, batch)
    loss, measured = shadow_field_loss(
        field,
        batch["image"],
        batch["target"],
        batch["valid"],
        batch["paper"],
        batch["boundary"],
        model.config,
    )
    return {
        "loss": loss,
        **{name: loss.new_tensor(value) for name, value in measured.items()},
    }


def split_counts(dataset):
    unavailable = sum(
        entry["status"] == "unavailable_reference" for entry in dataset.rejected
    )
    rejected = len(dataset.rejected) - unavailable
    return {
        "capture_variants": len(dataset.all_entries),
        "accepted": len(dataset),
        "rejected_upstream": rejected,
        "unavailable_reference": unavailable,
        "scorable_reference_variants": len(dataset) + rejected,
    }


def rejected_records(dataset):
    return [
        {"id": entry["id"], "status": entry["status"], "reason": entry["reason"]}
        for entry in dataset.rejected
    ]


def evaluate_sh(model, dataset):
    device = next(model.parameters()).device
    records = []

    for indices in validation_batches(dataset):
        batch = device_batch(dataset, indices, device)
        coefficients = model(batch["original_rgb"])
        field = model.field(coefficients, batch["geometry"][:, :3])
        error = (field - batch["illumination_linear"]).abs()

        for index, identifier in enumerate(batch["id"]):
            value = masked_mean(
                error[index : index + 1], batch["valid"][index : index + 1]
            )
            records.append(
                {"id": identifier, "status": "ok", "linear_field_mae": float(value)}
            )

    counts = split_counts(dataset)
    total = sum(record["linear_field_mae"] for record in records)
    score = (total + 1.5 * counts["rejected_upstream"]) / counts[
        "scorable_reference_variants"
    ]
    return {
        **counts,
        "selection_score": score,
        "accepted_linear_field_mae": total / len(records),
        "rejection_penalty": 1.5,
        "physical_environment_identified": False,
        "records": records + rejected_records(dataset),
    }


def metrics_for_tensor(image, batch, index):
    def rgb(name):
        return batch[name][index].cpu().numpy().transpose(1, 2, 0)

    return shadow_metrics(
        image[index].cpu().numpy().transpose(1, 2, 0),
        rgb("target"),
        batch["valid"][index].cpu().numpy(),
        rgb("blank"),
    )


def balanced_score(regions):
    values = [
        regions[name]["mae"] for name in REGIONS if regions[name]["mae"] is not None
    ]
    return float(np.mean(values))


def evaluate_correction(model, sh, dataset, *, ablations=False, baseline=None):
    device = next(model.parameters()).device
    records = []

    for indices in validation_batches(dataset, batch_size=2):
        batch = device_batch(dataset, indices, device)
        field = correction_fields(model, sh, batch)
        corrected, _ = corrected_shadow_pixels(batch["image"], field, model.config)
        methods = {"uncorrected": batch["image"], "corrected": corrected}

        if ablations:
            prior, _ = shadow_prior(batch["image"], batch["scan_valid"])
            methods["classical_prior"], _ = corrected_shadow_pixels(
                batch["image"], prior, model.config
            )

            for name in ("sh", "roi", "geometry"):
                alternative = correction_fields(model, sh, batch, ablation=name)
                methods["without_" + name], _ = corrected_shadow_pixels(
                    batch["image"], alternative, model.config
                )

        if baseline is not None:
            initial_field = correction_fields(baseline, sh, batch)
            methods["warm_start_with_current_conditioning"], _ = (
                corrected_shadow_pixels(batch["image"], initial_field, baseline.config)
            )

        for index, identifier in enumerate(batch["id"]):
            measured = {
                name: metrics_for_tensor(image, batch, index)
                for name, image in methods.items()
            }
            records.append({"id": identifier, "status": "ok", "methods": measured})

    counts = split_counts(dataset)
    summary = {}

    for method in records[0]["methods"]:
        scores = [balanced_score(row["methods"][method]) for row in records]
        summary[method] = {
            "accepted_balanced_mae": float(np.mean(scores)),
            "all_reference_balanced_mae": (sum(scores) + counts["rejected_upstream"])
            / counts["scorable_reference_variants"],
            "regions": {},
        }

        for region in REGIONS:
            values = [
                row["methods"][method][region]["mae"]
                for row in records
                if row["methods"][method][region]["mae"] is not None
            ]
            summary[method]["regions"][region] = {
                "captures": len(values),
                "mean_mae": float(np.mean(values)) if values else None,
                "p95_mae": float(np.percentile(values, 95)) if values else None,
            }

    return {
        **counts,
        "selection_score": summary["corrected"]["all_reference_balanced_mae"],
        "rejection_penalty": 1.0,
        "aggregation": "equal capture-variant weights; region MAE conditional on present pixels",
        "target_scope": "known UVDoc encoded-RGB composition; physical albedo unavailable",
        "methods": summary,
        "records": records + rejected_records(dataset),
    }


def experiment_datasets(manifest, seed):
    training = PredictedLightingPairs(manifest, "train", seed=seed)
    validation = PredictedLightingPairs(manifest, "validation", augment=False)
    train_ids = {entry["geometry_id"] for entry in training.all_entries}
    validation_ids = {entry["geometry_id"] for entry in validation.all_entries}

    if train_ids & validation_ids:
        raise ValueError("Lighting development geometries must be disjoint")

    metadata = {
        "training_sources": ["uvdoc-raw"],
        "pair_manifest_sha256": file_hash(manifest),
        "upstream_geometry_model_sha256": training.configuration[
            "geometry_model_sha256"
        ],
        "ground_truth_in_conditioning_inputs": False,
        "train_geometries": sorted(train_ids),
        "validation_geometries": sorted(validation_ids),
        "reference_scope": "known numerical RGB composition, not measured physical albedo",
    }
    return training, validation, metadata


def train_sh(manifest, output, *, steps=4000, seed=181, device="cuda", resume=False):
    training, validation, metadata = experiment_datasets(manifest, seed)
    return train_experiment(
        RawRGBLightingNet,
        training,
        validation,
        output,
        metadata={**metadata, "stage": "SH from original RGB only"},
        loss_function=sh_forward,
        evaluate=evaluate_sh,
        steps=steps,
        seed=seed,
        device=device,
        resume=resume,
    )


def train_correction(
    manifest,
    output,
    sh_checkpoint,
    *,
    initial=None,
    steps=8000,
    seed=191,
    device="cuda",
    resume=False,
):
    training, validation, metadata = experiment_datasets(manifest, seed)
    sh, sh_metadata = load_raw_sh_checkpoint(sh_checkpoint)

    if sh_metadata.get("pair_manifest_sha256") != file_hash(manifest):
        raise ValueError("Correction requires SH trained on the same predicted pairs")

    sh.to(device).eval().requires_grad_(False)

    def factory():
        base = None

        if initial is not None:
            base, previous = load_mobile_checkpoint(initial)

            if previous.get("training_sources") != ["uvdoc-raw"]:
                raise ValueError("Correction warm start requires UVDoc-only provenance")

        return ROICorrectionNet(base)

    return train_experiment(
        factory,
        training,
        validation,
        output,
        metadata={
            **metadata,
            "stage": "predicted geometry, original-RGB SH and ROI field correction",
            "sh_checkpoint_sha256": file_hash(sh_checkpoint),
            "initial_checkpoint_sha256": (
                None if initial is None else file_hash(initial)
            ),
            "prior_validity_input": "predicted scan mask; scoring mask never supplied",
        },
        loss_function=lambda model, batch: correction_forward(model, sh, batch),
        evaluate=lambda model, dataset: evaluate_correction(model, sh, dataset),
        steps=steps,
        seed=seed,
        device=device,
        learning_rate=3e-4 if initial is not None else 1e-3,
        resume=resume,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sh", "correction"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sh-checkpoint", type=Path)
    parser.add_argument("--initial", type=Path)
    arguments = vars(parser.parse_args())
    stage = arguments.pop("stage")
    arguments = {name: value for name, value in arguments.items() if value is not None}

    if stage == "sh":
        if "initial" in arguments or "sh_checkpoint" in arguments:
            parser.error("SH training starts from the raw-photo predictor")

        report = train_sh(**arguments)
    else:
        if "sh_checkpoint" not in arguments:
            parser.error("Correction requires --sh-checkpoint")

        report = train_correction(**arguments)

    print(
        json.dumps(
            {
                name: value
                for name, value in report.items()
                if name != "best_validation"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
