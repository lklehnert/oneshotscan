"""Measure fold sampling and coordinate error using annotations only for scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.foreground import ForegroundPages
from oneshotscan.data.io import write_json
from oneshotscan.evaluation.photo_geometry import distribution, sample_grid
from oneshotscan.geometry.forward_query import load_forward_checkpoint
from oneshotscan.geometry.latent_query import material_queries
from oneshotscan.roi.folds import (
    fold_importance_target,
    project_fold_angles,
    surface_fold_angles,
)
from oneshotscan.roi.model import load_roi_checkpoint
from oneshotscan.roi.supervision import importance_target


def probability_mass(density, mask, region):
    density = np.where(mask, density, 0).astype(np.float64)
    uniform = mask.astype(np.float64) / max(int(mask.sum()), 1)
    weighted = density / max(float(density.sum()), 1e-12)
    probability = 0.25 * uniform + 0.75 * weighted
    fraction = float((region & mask).sum() / max(int(mask.sum()), 1))
    mass = float(probability[region].sum())
    return {
        "foreground_area_fraction": fraction,
        "sampling_probability": mass,
        "enrichment_over_uniform": mass / fraction if fraction > 0 else None,
        "expected_queries_4096": 4096 * mass,
    }


def audit(manifest, boundary, roi, grid, output, *, device="cuda", limit=None):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Fold audit requires a fresh output directory")

    roi_model, _ = load_roi_checkpoint(roi)
    query_model, _ = load_forward_checkpoint(grid)
    roi_model.to(device).eval()
    query_model.to(device).eval()
    dataset = ForegroundPages(
        manifest,
        "validation",
        input_size=query_model.config.input_size,
        boundary_checkpoint=boundary,
    )
    nominal = material_queries((89, 61), device=device)
    uv = nominal[0].cpu().numpy()
    records = []
    all_errors = []
    fold_errors = []
    residual_limits = []
    output.mkdir(parents=True)

    for index in range(len(dataset) if limit is None else min(limit, len(dataset))):
        item = dataset[index]

        if item["rejected"]:
            records.append(item)
            all_errors.extend([320.0] * len(uv))
            continue

        image = item["image"][None].to(device)
        mask_tensor = item["mask"][None].to(device)
        mask = item["mask"][0].numpy().astype(bool)
        material = item["material_uv"].permute(1, 2, 0).numpy()
        support = item["label_support"][0].numpy().astype(bool)
        xyz = item["canonical_xyz"].numpy()
        angles = project_fold_angles(xyz, material, support)
        old_target, valid = importance_target(material, support, mask)
        fold_target, fold_valid = fold_importance_target(material, support, mask, xyz)
        fold_region = (angles >= np.deg2rad(10)) & valid & fold_valid
        boundary_band = mask & ~cv2.erode(
            mask.astype(np.uint8), np.ones((13, 13), np.uint8)
        ).astype(bool)
        reference = sample_grid(item["canonical_xy"].numpy(), uv)
        homogeneous = np.column_stack((reference, np.ones(len(reference))))
        local = homogeneous @ np.linalg.inv(item["unit_to_photo"].numpy()).T
        local = local[:, :2] / local[:, 2:]
        inside = ((local >= 0) & (local <= 1)).all(-1)
        coordinates = torch.from_numpy(local.astype(np.float32))[None].to(device)

        with torch.inference_mode():
            scores = roi_model(image, mask_tensor)[0, 0].cpu().numpy()
            prediction, _ = query_model.query_chunks(
                image, mask_tensor, coordinates.clamp(0, 1)
            )
            error = torch.linalg.vector_norm(prediction - nominal, dim=-1)[0]
            error = error.cpu().numpy() * 320

        error[~inside] = 320
        material_angles = sample_grid(surface_fold_angles(xyz)[..., None], uv)[:, 0]
        folded_queries = material_angles >= np.deg2rad(10)
        all_errors.extend(error.tolist())
        fold_errors.extend(error[folded_queries].tolist())
        displacement = np.max(np.abs(local - uv), axis=-1)
        residual_limits.extend(displacement[inside].tolist())
        record = {
            "id": item["id"],
            "rejected": False,
            "maximum_reference_normal_turn_degrees": float(
                np.rad2deg(material_angles.max())
            ),
            "fold_scoring_queries": int(folded_queries.sum()),
            "forward_uv_error_320_paper_frame": distribution(error),
            "fold_forward_uv_error_320_paper_frame": distribution(
                error[folded_queries]
            ),
            "unrepresentable_with_half_frame_residual": int(
                ((displacement > 0.5) & inside).sum()
            ),
            "fold_sampling": {
                "learned": probability_mass(scores, mask, fold_region),
                "old_target": probability_mass(old_target, mask, fold_region),
                "normal_change_target": probability_mass(
                    fold_target, mask, fold_region
                ),
            },
            "predicted_boundary_band_sampling": probability_mass(
                scores, mask, boundary_band
            ),
        }
        records.append(record)

        if (index + 1) % 25 == 0:
            print(json.dumps({"audited": index + 1}), flush=True)

    folded = [
        record
        for record in records
        if not record["rejected"] and record["fold_scoring_queries"] > 0
    ]
    report = {
        "schema": "oneshotscan-fold-prediction-audit-v1",
        "protocol": {
            "capture_variants": len(records),
            "metric_frame": "normalized paper UV multiplied by 320, not source pixels",
            "scoring_grid_hw": [89, 61],
            "fold_threshold_normal_turn_degrees": 10,
            "annotation_role": "ROI target and response scoring only",
            "scoring_queries": "annotation source positions; not scanner inference inputs",
            "validation_status": "repeatedly consumed development split",
            "sha256": {
                str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for path in (manifest, boundary, roi, grid, __file__)
            },
        },
        "forward_uv_error_320_paper_frame": distribution(all_errors),
        "fold_forward_uv_error_320_paper_frame": distribution(fold_errors),
        "fold_captures": len(folded),
        "reference_displacement_from_identity": distribution(residual_limits),
        "fold_sampling_enrichment_median": {
            name: (
                float(
                    np.median(
                        [
                            record["fold_sampling"][name]["enrichment_over_uniform"]
                            for record in folded
                            if record["fold_sampling"][name]["enrichment_over_uniform"]
                            is not None
                        ]
                    )
                )
                if folded
                else None
            )
            for name in ("learned", "old_target", "normal_change_target")
        },
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = audit(**vars(arguments))
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"per_sample", "protocol"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
