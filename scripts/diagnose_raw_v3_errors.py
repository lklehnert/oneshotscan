"""Explain frozen v2 errors with NON-DEPLOYABLE label-fitted geometry oracles."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import load_mat_array
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid


def summarize(errors):
    values = np.concatenate([x.ravel() for x in errors])
    return {
        "median_px": float(np.median(values)),
        "p95_px": float(np.quantile(values, 0.95)),
        "rms_px": float(np.sqrt(np.mean(values**2))),
    }


def diagnose(root, frozen, output):
    output.mkdir(parents=True, exist_ok=False)
    errors = {
        key: []
        for key in (
            "v2_balanced",
            "label_fit_affine",
            "label_fit_homography",
            "grid45_floor_on_grid89",
        )
    }
    records = []
    for metadata_path in sorted((root / "metadata_sample").glob("*.json")):
        identifier = metadata_path.stem
        metadata = json.loads(metadata_path.read_text())
        reference89 = load_mat_array(
            root / "grid2d" / (metadata["geom_name"] + ".mat"), "grid2d"
        ).astype(float)
        if reference89.shape != (89, 61, 2):
            raise ValueError("Unexpected native benchmark lattice")
        reference = reference89[::2, ::2]
        with np.load(
            frozen / identifier / "flip4" / "backward-map.npz", allow_pickle=False
        ) as saved:
            predicted = saved["xy"]
        candidates = [
            sample_grid(np.rot90(predicted, k), uv_lattice(reference.shape[:2]))
            for k in range(4)
        ]
        predicted = min(
            candidates,
            key=lambda xy: np.median(np.linalg.norm(xy - reference, axis=-1)),
        )
        x, y = predicted.reshape(-1, 2), reference.reshape(-1, 2)
        design = np.column_stack([x, np.ones(len(x))])
        affine = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        matrix, _ = cv2.findHomography(x, y, method=0)
        if matrix is None:
            raise ValueError("Oracle homography fit is singular")
        homography = cv2.perspectiveTransform(x[None], matrix)[0]
        projected = sample_grid(reference, uv_lattice(reference89.shape[:2]))
        case = {
            "v2_balanced": np.linalg.norm(x - y, axis=-1),
            "label_fit_affine": np.linalg.norm(affine - y, axis=-1),
            "label_fit_homography": np.linalg.norm(homography - y, axis=-1),
            "grid45_floor_on_grid89": np.linalg.norm(projected - reference89, axis=-1),
        }
        for key, value in case.items():
            errors[key].append(value)
        records.append(
            {"id": identifier, "summary": {k: summarize([v]) for k, v in case.items()}}
        )
    report = {
        "warning": "Label-fitted diagnostic oracles only. Not inference, an achieved correction, or independent validation.",
        "dataset": "Consumed UVDoc50 development/regression set",
        "floor_note": "Interpolation of measured 45x31 labels at measured 89x61 nodes; does not measure annotation noise or learning accuracy.",
        "summary": {k: summarize(v) for k, v in errors.items()},
        "per_sample": records,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / "errors.npz", **{k: np.stack(v) for k, v in errors.items()}
    )
    return report["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument(
        "--frozen", type=Path, default=Path("artifacts/raw-models-uvdoc-v2")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/raw-v3-error-diagnosis")
    )
    print(json.dumps(diagnose(**vars(parser.parse_args())), indent=2))
