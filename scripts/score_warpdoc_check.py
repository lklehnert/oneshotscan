"""Score frozen outputs with a common sparse real-photo correspondence proxy.

Not dense ground-truth geometry, not PSNR, not a new published-benchmark score.
Development and confirmation are separate explicit invocations; inference is
never rerun and no reference-dependent choice changes any output image/grid.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.evaluation.paired_geometry import (
    common_correspondences,
    invert_grid,
    affine_gauge_errors,
)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    inference = json.loads((args.predictions / "report.json").read_text())
    records = []
    pooled = {}
    suffix = "0000" if args.split == "development" else "0001"
    for row in inference["per_sample"]:
        category, identifier = row["id"].rsplit("-", 1)
        if identifier != suffix:
            continue
        source_path = Path(row["image"])
        assert (
            hashlib.sha256(source_path.read_bytes()).hexdigest() == row["file_sha256"]
        )
        reference_path = args.data / "digital" / category / (identifier + ".jpg")
        photo, reference = read_rgb(source_path), read_rgb(reference_path)
        source_xy, target_xy = common_correspondences(photo, reference)
        record = {
            "id": row["id"],
            "common_mutual_matches": len(source_xy),
            "methods": {},
        }
        arrays = {"source_xy": source_xy, "reference_xy": target_xy}
        if len(source_xy) < 12:
            record["insufficient_matches"] = True
        for name, method in row["methods"].items():
            uv = np.zeros_like(source_xy)
            valid = np.zeros(len(source_xy), bool)
            if method["failure"] is None and len(source_xy):
                with np.load(
                    args.predictions / row["id"] / name / "backward-map.npz",
                    allow_pickle=False,
                ) as saved:
                    uv, valid = invert_grid(
                        saved["xy"], source_xy, alignment=str(saved["grid_alignment"])
                    )
            error, evaluation, calibration = affine_gauge_errors(
                uv, valid, target_xy, reference.shape[:2]
            )
            arrays[name + "_errors_diagonal"] = error
            arrays[name + "_uv"] = uv
            arrays[name + "_supported"] = valid
            arrays["evaluation_indices"], arrays["calibration_indices"] = (
                evaluation,
                calibration,
            )
            record["methods"][name] = {
                "median_diagonal": float(np.median(error)) if len(error) else None,
                "p95_diagonal": float(np.quantile(error, 0.95)) if len(error) else None,
                "source_match_coverage": float(valid.mean()) if len(valid) else 0,
                "inference_failure": method["failure"],
            }
            pooled.setdefault(name, []).extend(error.tolist())
        np.savez_compressed(args.output / (row["id"] + ".npz"), **arrays)
        records.append(record)
        print(row["id"], len(source_xy), record["methods"], flush=True)
    write_json(
        args.output / "report.json",
        {
            "schema": "warpdoc-sparse-common-matches-v2",
            "split": args.split,
            "captures": len(records),
            "captures_with_at_least_12_common_matches": sum(
                x["common_mutual_matches"] >= 12 for x in records
            ),
            "metric": "Euclidean reference transfer residual / reference diagonal, held-out common SIFT matches after calibration-only affine gauge. A PROXY, NOT measured dense geometry.",
            "limitations": "No per-method matching/outlier filtering. False/repeated-text SIFT matches remain. Unsupported/rejected points receive one-diagonal penalty. Public pretrained-model benchmark; not new captures. Six cases per split, not statistical universality.",
            "summary": {
                name: {
                    "median_diagonal": float(np.median(v)),
                    "p95_diagonal": float(np.quantile(v, 0.95)),
                    "macro_mean_capture_median_nonempty": float(
                        np.mean(
                            [
                                x["methods"][name]["median_diagonal"]
                                for x in records
                                if x["methods"][name]["median_diagonal"] is not None
                            ]
                        )
                    ),
                    "captures_with_nonempty_evaluation": sum(
                        x["methods"][name]["median_diagonal"] is not None
                        for x in records
                    ),
                }
                for name, v in pooled.items()
                if v
            },
            "per_sample": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path("artifacts/raw-models-warpdoc-v2")
    )
    parser.add_argument("--data", type=Path, default=Path("data/warpdoc-check-v2"))
    parser.add_argument(
        "--split", choices=["development", "confirmation"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
