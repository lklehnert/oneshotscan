"""Post-training component diagnostics for the fixed-eight token control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.deformation_token_training import (
    configure,
    source_hashes,
    training_batch,
)
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.pipeline.deformation_token_scanner import DeformationTokenScanner


@torch.no_grad()
def component_maps(codec, prediction, target):
    """Substitute annotation components only after the RGB prediction exists."""
    target_affine, target_residual = codec.split_affine(target)
    target_pose = codec.affine_grid(target_affine)
    predicted_pose = codec.affine_grid(prediction["affine"])
    predicted_residual = prediction["grid"] - predicted_pose
    _, target_codes = codec.encode(target_residual)
    _, correcting_codes = codec.encode(target - predicted_pose)
    return {
        "rgb_prediction": prediction["grid"],
        "rgb_pose_only": predicted_pose,
        "annotation_pose_rgb_codes": target_pose + predicted_residual,
        "rgb_pose_annotation_codes": predicted_pose + correcting_codes,
        "annotation_pose_annotation_codes": target_pose + target_codes,
    }


@torch.no_grad()
def code_agreement(codec, prediction, target):
    """Report index agreement separately from coordinate reconstruction error."""
    target_affine, target_residual = codec.split_affine(target)
    fixed, _ = codec.encode(target_residual)
    predicted_pose = codec.affine_grid(prediction["affine"])
    remaining = codec.patches(target - predicted_pose)
    dynamic_matches = []

    for stage, book in enumerate(codec.books):
        desired = codec.nearest(remaining, book)
        chosen = prediction["indices"][..., stage]
        dynamic_matches.append((chosen == desired).float().mean())
        remaining = remaining - book[chosen]

    fixed_matches = (prediction["indices"] == fixed).float().mean((0, 1))
    return {
        "fixed_affine_oracle_index_agreement_by_stage": fixed_matches.cpu().tolist(),
        "current_prediction_oracle_index_agreement_by_stage": torch.stack(
            dynamic_matches
        )
        .cpu()
        .tolist(),
    }


def audit(checkpoint, manifest, output, *, device="cuda"):
    checkpoint, manifest, output = map(Path, (checkpoint, manifest, output))
    summary_path = checkpoint.parent / "summary.json"

    if not summary_path.is_file() or not checkpoint.is_file():
        raise ValueError("The audit requires a completed fixed-eight control")

    if output.exists():
        raise FileExistsError("An audit requires a fresh output directory")

    summary = json.loads(summary_path.read_text())
    identity = summary["identity"]

    if (
        not identity["fixed_eight"]
        or summary["final"]["step"] != identity["steps"]
        or file_hash(checkpoint) != summary["checkpoint_sha256"]
        or file_hash(manifest) != identity["manifest_sha256"]
    ):
        raise ValueError("The completed control identity differs from its files")

    configure(identity["seed"], device)
    scanner = DeformationTokenScanner(checkpoint, device=device)
    model = scanner.model
    pages = RGBPages(manifest, "train", seed=identity["seed"])
    groups = {
        source: [
            index
            for index, entry in enumerate(pages.entries)
            if entry["source_dataset"] == source
        ]
        for source in sorted({entry["source_dataset"] for entry in pages.entries})
    }
    indices = [index for source in sorted(groups) for index in groups[source][:4]]
    identifiers = [pages.entries[index]["id"] for index in indices]

    if identifiers != summary["fixed_training_ids"] or len(indices) != 8:
        raise ValueError("The reconstructed fixed training capture order differs")

    if pages.input_hw != (640, 640):
        raise ValueError("This diagnostic reports the prepared 640-pixel frame")

    image, target, _ = training_batch(pages, indices, model.config, device)
    records, pooled, agreements = [], {}, []

    with torch.no_grad():
        for start in range(0, 8, 4):
            expected = target[start : start + 4]
            prediction = model(image[start : start + 4])
            variants = component_maps(model.codec, prediction, expected)
            agreements.append(code_agreement(model.codec, prediction, expected))
            errors = {
                name: (grid - expected).square().sum(1).sqrt().cpu().numpy() * 320
                for name, grid in variants.items()
            }

            for name, values in errors.items():
                pooled.setdefault(name, []).extend(values.ravel().tolist())

            for offset in range(4):
                records.append(
                    {
                        "id": identifiers[start + offset],
                        "components_prepared640_px": {
                            name: distribution(values[offset].ravel())
                            for name, values in errors.items()
                        },
                    }
                )

    agreement = {
        name: np.mean([part[name] for part in agreements], axis=0).tolist()
        for name in agreements[0]
    }
    report = {
        "role": "training-only annotation-assisted component diagnostic",
        "qualifying_scanner_result": False,
        "native_source_evaluation": False,
        "captures": len(records),
        "frame": "prepared 640x640 photo pixels; all 89x61 material nodes",
        "components_prepared640_px": {
            name: distribution(values) for name, values in pooled.items()
        },
        "code_agreement": agreement,
        "checkpoint_sha256": file_hash(checkpoint),
        "manifest_sha256": file_hash(manifest),
        "source_sha256": source_hashes(),
        "per_sample": records,
        "limitations": [
            "Ground-truth substitutions follow an already completed RGB prediction",
            "Coordinate diagnostics omit rendering-support and rejection penalties",
            "Index agreement does not imply low coordinate error",
        ],
    }
    output.mkdir(parents=True)
    write_json(output / "report.json", report)
    print(json.dumps(report["components_prepared640_px"], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
