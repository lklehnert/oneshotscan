"""Evaluate photo-only lighting and its predicted conditioning inputs."""

import argparse
import json
from pathlib import Path

import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import file_hash
from oneshotscan.lighting.experiment import configure_runtime
from oneshotscan.lighting.mobile_correction import load_mobile_checkpoint
from oneshotscan.lighting.paired_data import PredictedLightingPairs
from oneshotscan.lighting.photo_training import evaluate_correction, evaluate_sh
from oneshotscan.lighting.raw_sh import load_raw_sh_checkpoint
from oneshotscan.lighting.roi_correction import (
    ROICorrectionNet,
    load_roi_correction_checkpoint,
)


def evaluate(
    manifest,
    sh_checkpoint,
    correction_checkpoint,
    output,
    *,
    initial=None,
    device="cpu",
):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Lighting evaluation needs a fresh output directory")

    configure_runtime(seed=191, device=device)
    device = torch.device(device)
    dataset = PredictedLightingPairs(manifest, "validation", augment=False)
    sh, sh_metadata = load_raw_sh_checkpoint(sh_checkpoint)
    correction, correction_metadata = load_roi_correction_checkpoint(
        correction_checkpoint
    )
    manifest_hash = file_hash(manifest)

    if any(
        metadata.get("pair_manifest_sha256") != manifest_hash
        for metadata in (sh_metadata, correction_metadata)
    ):
        raise ValueError("Lighting checkpoints and paired evaluation corpus differ")

    if correction_metadata.get("sh_checkpoint_sha256") != file_hash(sh_checkpoint):
        raise ValueError(
            "Correction was trained with a different original-photo SH model"
        )

    sh.to(device).eval().requires_grad_(False)
    correction.to(device).eval().requires_grad_(False)
    baseline = None

    if initial is not None:
        base, provenance = load_mobile_checkpoint(initial)

        if provenance.get("training_sources") != ["uvdoc-raw"]:
            raise ValueError("Warm-start comparison requires UVDoc-only provenance")

        baseline = ROICorrectionNet(base).to(device).eval().requires_grad_(False)

    protocol = {
        "role": "development validation on repeatedly used capture-disjoint geometries",
        "pair_manifest_sha256": manifest_hash,
        "original_photo_sh_sha256": file_hash(sh_checkpoint),
        "correction_sha256": file_hash(correction_checkpoint),
        "warm_start_sha256": None if initial is None else file_hash(initial),
        "geometry_model_sha256": dataset.configuration["geometry_model_sha256"],
        "conditioning_inputs": [
            "predicted rectified RGB",
            "predicted relative geometry",
            "SH predicted from original RGB only",
            "learned foreground ROI mapped by predicted geometry",
        ],
        "ground_truth_in_model_inputs": False,
        "physical_environment_or_albedo_identified": False,
        "ablation_definitions": {
            "without_sh": "directional SH coefficients set to zero; predicted DC retained",
            "without_roi": "ROI constant over predicted scan validity",
            "without_geometry": "front-facing unit normal and zero grid-derivative channels",
            "classical_prior": "RGB-derived prior field with the same gain bounds",
            "warm_start_with_current_conditioning": "unchanged initialization weights with current predicted inputs",
        },
        "mobile_latency_measured": False,
    }
    output.mkdir(parents=True)
    write_json(output / "protocol.json", protocol)

    with torch.inference_mode():
        sh_result = evaluate_sh(sh, dataset)
        correction_result = evaluate_correction(
            correction, sh, dataset, ablations=True, baseline=baseline
        )

    report = {"protocol": protocol, "sh": sh_result, "correction": correction_result}
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sh-checkpoint", required=True, type=Path)
    parser.add_argument("--correction-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    report = evaluate(**vars(parser.parse_args()))
    summary = {
        "sh": {key: value for key, value in report["sh"].items() if key != "records"},
        "correction": {
            key: value
            for key, value in report["correction"].items()
            if key != "records"
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
