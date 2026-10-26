"""Score the classical cloud-fitting floor using annotation-only oracle queries."""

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
from oneshotscan.geometry.cloud import bilinear_design, regularize_cloud
from oneshotscan.geometry.compact_grid import transform_points
from oneshotscan.geometry.forward_inference import boundary_queries
from oneshotscan.geometry.resample import masked_bilinear_samples
from oneshotscan.roi.model import load_roi_checkpoint
from oneshotscan.roi.sampling import sample_image_queries


def audit(manifest, boundary, roi, output, *, limit=None):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Cloud-floor scoring requires a fresh output")

    dataset = ForegroundPages(manifest, "validation", boundary_checkpoint=boundary)
    model, _ = load_roi_checkpoint(roi)
    model.eval()
    row, column = np.meshgrid(
        np.linspace(0, 1, 177), np.linspace(0, 1, 121), indexing="ij"
    )
    scoring_uv = np.stack((column, row), -1).reshape(-1, 2)
    settings = ((65, 49, 0.2), (65, 49, 0.03), (89, 61, 0.03), (89, 61, 0.003))
    pooled = {str(setting): [] for setting in settings}
    records = []
    output.mkdir(parents=True)

    count = len(dataset) if limit is None else min(limit, len(dataset))

    for index in range(count):
        item = dataset[index]
        if item["rejected"]:
            records.append(item)

            for errors in pooled.values():
                errors.extend([452.54834] * len(scoring_uv))

            continue

        with torch.inference_mode():
            scores = model(item["image"][None], item["mask"][None])[0, 0]
            sampled = sample_image_queries(
                scores,
                item["mask"][0],
                4096,
                uniform_fraction=0.25,
                generator=torch.Generator().manual_seed(131),
            )[0].numpy()

        contour = boundary_queries(item["mask"][0].numpy(), 256)
        query_xy = np.concatenate((sampled, contour))
        size = item["material_uv"].shape[-1]
        uv, observed = masked_bilinear_samples(
            item["material_uv"].permute(1, 2, 0).numpy(),
            query_xy * (size - 1),
            item["label_support"][0].numpy(),
        )
        query_xy, uv = query_xy[observed], uv[observed]
        uv = np.clip(uv, 0, 1)
        shape = sample_grid(item["canonical_xyz"].numpy(), uv)
        reference = sample_grid(item["canonical_xy"].numpy(), scoring_uv)
        record = {
            "id": item["id"],
            "rejected": False,
            "supported_oracle_queries": int(observed.sum()),
            "settings": {},
        }

        for rows, columns, smoothing in settings:
            key = str((rows, columns, smoothing))
            try:
                fitted = regularize_cloud(
                    query_xy, uv, shape, grid_hw=(rows, columns), smoothing=smoothing
                )
                mapped = bilinear_design(scoring_uv, (rows, columns)) @ (
                    fitted["xy_unit"].reshape(-1, 2)
                )
                photo = transform_points(mapped, item["unit_to_photo"].numpy())
                errors = np.linalg.norm(photo - reference, axis=-1)
            except ValueError as error:
                errors = np.full(len(scoring_uv), 452.54834)
                record["settings"][key] = {
                    "status": "rejected",
                    "reason": str(error),
                    "error": distribution(errors),
                }
            else:
                record["settings"][key] = {
                    "status": "ok",
                    "error": distribution(errors),
                }

            pooled[key].extend(errors.tolist())

        records.append(record)

    report = {
        "schema": "oneshotscan-classical-cloud-oracle-floor-v1",
        "annotation_role": "oracle fitting/scoring diagnostic; never production inference",
        "metric_frame": "320-square composition source pixels; not native-photo pixels",
        "protocol": {
            "captures": count,
            "complete_validation_split": count == len(dataset),
            "queries": "4096 RGB-ROI + 256 RGB-boundary",
            "oracle_support": "unsupported annotation queries discarded explicitly",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "pooled": {key: distribution(value) for key, value in pooled.items()},
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = audit(**vars(arguments))
    print(json.dumps(report["pooled"], indent=2))


if __name__ == "__main__":
    main()
