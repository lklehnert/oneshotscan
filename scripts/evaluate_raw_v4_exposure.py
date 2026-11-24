"""Train and test a signed exposure convention separately from the light field."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.anchor_fusion import fuse_anchored
from research.raw_v4_methods.exposure_gauge import (
    MAX_SHIFT,
    descriptor,
    fit_gauge,
    shift_exposure,
)
from research.raw_v4_methods.intrinsic import (
    calibrate_relative,
    infer_field,
    load_intrinsic,
    project_field,
    render_field,
    uses_context,
    white_exposure,
)
from scripts.adapt_raw_v4_intrinsic import FORBIDDEN_GROUPS, VALIDATION_GROUPS
from scripts.evaluate_raw_v4_intrinsic import measures, paired_inputs, summarize
from scripts.evaluate_raw_v4_regional import EXTERNAL, sha256


def restore(model, image, mask, *, prior="network"):
    net, edge, mode = model
    h, w = mask.shape
    xy = np.float32([[[0, 0], [w - 1, 0]], [[0, h - 1], [w - 1, h - 1]]])
    coarse = infer_field(net, image, mask, edge, context=uses_context(mode))
    field = calibrate_relative(project_field(coarse, xy, (h, w), (h, w)))
    if prior == "anchored-gated":
        field = fuse_anchored(image, mask, field)[prior]

    result = render_field(image, mask, field)
    features, gate = descriptor(
        image, result.corrected, result.requested_log_gain, mask
    )
    return result, features, gate


def desired_shift(estimated, target):
    """Existing exposure-oracle statistic, used only as a training label."""
    estimate = srgb_to_linear(estimated).mean(axis=-1)
    truth = srgb_to_linear(target).mean(axis=-1)
    credible = (truth > 0.1) & (estimate > 0.035)
    if credible.sum() < 24:
        return 0.0

    label = np.median(np.log(truth[credible]) - np.log(estimate[credible]))
    return float(np.clip(label, -MAX_SHIFT, MAX_SHIFT))


def training_rows(model, pairs, *, prior):
    records = []
    for case, photo, target, _ in paired_inputs("Kligler", pairs, partition="train"):
        group = case.rsplit("_", 1)[0]
        if group in FORBIDDEN_GROUPS:
            raise ValueError(f"Forbidden test document in training manifest: {case}")

        support = np.ones(photo.shape[:2], dtype=bool)
        for clean, image in ((False, photo), (True, target)):
            result, x, gate = restore(model, image, support, prior=prior)
            y = desired_shift(result.corrected, target)
            records.append((group, clean, x, gate, y))

        if (len(records) // 2) % 24 == 0:
            print(f"train features: {len(records) // 2}/272 pairs", flush=True)

    return records


def unpack(records):
    groups, clean, features, gate, target = zip(*records, strict=True)
    counts = Counter(groups)
    weights = [(0.34 if c else 0.66) / counts[g] for g, c in zip(groups, clean)]
    return tuple(np.asarray(values) for values in (features, gate, target, weights))


def estimate_gauge(rows):
    train = unpack([row for row in rows if row[0] not in VALIDATION_GROUPS])
    valid = unpack([row for row in rows if row[0] in VALIDATION_GROUPS])
    x, gate, target, weights = valid
    trials = []

    for ridge in (0.015, 0.05, 0.15, 0.5, 1.5):
        model = fit_gauge(*train, ridge=ridge)
        mae = np.average(np.abs(model.predict(x, gate) - target), weights=weights)
        trials.append((float(mae), ridge, model))

    loss, ridge, gauge = min(trials, key=lambda entry: entry[0])
    return gauge, {
        "ridge": ridge,
        "dev_log_shift_mae": loss,
        "dev_no_shift_mae": float(np.average(np.abs(target), weights=weights)),
        "train_replays": len(train[1]),
        "dev_replays": len(valid[1]),
        "train_groups": sorted({row[0] for row in rows} - VALIDATION_GROUPS),
        "dev_groups": sorted(VALIDATION_GROUPS),
        "feature_center": gauge.center.tolist(),
        "feature_scale": gauge.scale.tolist(),
        "coefficients": gauge.coefficients.tolist(),
    }


def exposure_arms(model, gauge, image, support, *, prior):
    result, features, gate = restore(model, image, support, prior=prior)
    shift = float(gauge.predict(features, gate))
    whitened = white_exposure(
        image, result.corrected, support, result.requested_log_gain
    )
    return {
        "raw": image,
        "relative": result.corrected,
        "fixed-white": whitened.corrected,
        "calibrated-gauge": shift_exposure(result.corrected, support, shift),
    }, shift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pairs", type=Path, default=Path("data/paired-shadow-research")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--prior", choices=("network", "anchored-gated"), default="network"
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model = load_intrinsic(args.weights, args.device)
    gauge, fit = estimate_gauge(training_rows(model, args.pairs, prior=args.prior))
    fit["field_prior"] = args.prior
    write_json(args.output / "fit.json", fit)
    hashes = {str(args.weights): sha256(args.weights)}

    for split in EXTERNAL:
        records = []
        for case, photo, target, shadow in paired_inputs(split, args.pairs):
            support = np.ones(shadow.shape, dtype=bool)
            images, shift = exposure_arms(
                model, gauge, photo, support, prior=args.prior
            )
            clean, clean_shift = exposure_arms(
                model, gauge, target, support, prior=args.prior
            )
            records.append(
                {
                    "case": case,
                    "shift": shift,
                    "clean_shift": clean_shift,
                    "scores": measures(images, target, support, shadow),
                    "clean": measures(clean, target, support),
                }
            )
            print(f"{split}/{case}", flush=True)

        destination = args.output / split
        destination.mkdir()
        write_json(
            destination / "report.json",
            {
                "split": split,
                "evaluation": "separate bounded signed exposure convention",
                "weights": hashes,
                "options": {"max_abs_log_shift": MAX_SHIFT, "training": fit},
                "macro": summarize(records, "scores"),
                "clean": summarize(records, "clean"),
                "per_case": records,
            },
        )


if __name__ == "__main__":
    main()
