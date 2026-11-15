"""Predefined UVDoc geometry-only inference ablations; never fits to labels.

The old 50-image UVDoc benchmark is DEVELOPMENT evidence, not a new holdout.
Each sample's complete predictions are saved before its labels are opened.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.io import load_mat_array, read_rgb, write_json
from oneshotscan.geometry.equivariant_grid import (
    align_chart,
    consensus,
    transformed_predictions,
    uv_lattice,
)
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from oneshotscan.pipeline.raw_scan import check_grid, render_raw, sample_grid


def hypotheses(predictor, photo):
    grids, diagnostics = transformed_predictions(predictor, photo)
    methods = {"v1": grids["r0"]}
    failures = {}
    for name, keys, reduction in [
        ("flip4_mean", ["r0", "r2", "r0m", "r2m"], "mean"),
        ("d4_mean", list(grids), "mean"),
        ("d4_median", list(grids), "median"),
    ]:
        try:
            methods[name] = consensus(grids, keys, reduction=reduction)
        except ValueError as error:
            failures[name] = str(error)

    # Two-pass geometry is exploratory: the second RGB is ANALYSIS ONLY.
    # Final output would still sample the captured original once via composition.
    first = methods["v1"]
    analysis_hw = (712, 488)
    image, _ = render_raw(photo, first, analysis_hw)
    residual = predictor.predict_frame(image)["xy"]
    identity = uv_lattice(first.shape[:2]) * [analysis_hw[1] - 1, analysis_hw[0] - 1]
    residual, _, _ = align_chart(residual, identity)
    uv = residual / [analysis_hw[1] - 1, analysis_hw[0] - 1]
    for fraction in (0.5, 1.0):
        key = f"iterate_{fraction}"
        location = (1 - fraction) * uv_lattice(first.shape[:2]) + fraction * uv
        if np.any(location < 0) or np.any(location > 1):
            failures[key] = "residual needs unsupported extrapolation"
            continue
        try:
            composed = sample_grid(first, location)
            check_grid(composed)
            methods[key] = composed
        except ValueError as error:
            failures[key] = str(error)
    return methods, grids, diagnostics, failures


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    predictor = RGBGridPredictor(args.checkpoint, device=args.device)
    records = []
    pooled = {}
    for number in range(args.start, args.stop):
        identifier = f"{number:05d}"
        photo = read_rgb(args.data / "img" / (identifier + ".png"))
        start = time.perf_counter()
        methods, candidates, diagnostic, failures = hypotheses(predictor, photo)
        elapsed = time.perf_counter() - start
        np.savez_compressed(args.output / (identifier + "-predictions.npz"), **methods)
        np.savez_compressed(
            args.output / (identifier + "-candidates.npz"), **candidates
        )
        # Labels are scorer-only. No per-image method selection or fitting.
        metadata = json.loads(
            (args.data / "metadata_sample" / (identifier + ".json")).read_text()
        )
        reference = load_mat_array(
            args.data / "grid2d" / (metadata["geom_name"] + ".mat"), "grid2d"
        )[::2, ::2]
        uv = uv_lattice(reference.shape[:2])
        scores, errors = {}, {}
        all_names = [
            "v1",
            "flip4_mean",
            "d4_mean",
            "d4_median",
            "iterate_0.5",
            "iterate_1.0",
        ]
        for name in all_names:
            if name not in methods:
                error = np.full(reference.shape[:2], np.hypot(*photo.shape[:2]))
            else:
                aligned = [
                    sample_grid(np.rot90(methods[name], k), uv) for k in range(4)
                ]
                deviations = [np.linalg.norm(x - reference, axis=-1) for x in aligned]
                index = int(np.argmin([np.median(x) for x in deviations]))
                error = deviations[index]
                xy = aligned[index]
                unsupported = (
                    (xy[..., 0] < 0)
                    | (xy[..., 0] > photo.shape[1] - 1)
                    | (xy[..., 1] < 0)
                    | (xy[..., 1] > photo.shape[0] - 1)
                )
                error[unsupported] = np.hypot(*photo.shape[:2])
            pooled.setdefault(name, []).extend(error.ravel().tolist())
            errors[name] = error
            scores[name] = {
                "median": float(np.median(error)),
                "p95": float(np.quantile(error, 0.95)),
            }
        np.savez_compressed(args.output / (identifier + "-errors.npz"), **errors)
        records.append(
            {
                "id": identifier,
                "seconds_all_methods": elapsed,
                "scores": scores,
                "diagnostics": diagnostic,
                "failures": failures,
            }
        )
        print(
            identifier,
            {k: round(v["median"], 3) for k, v in scores.items()},
            flush=True,
        )
    write_json(
        args.output / "report.json",
        {
            "schema": "uvdoc-predefined-refinements-v2",
            "device": args.device,
            "checkpoint_sha256": predictor.checkpoint_sha256,
            "note": "Previously used UVDoc development benchmark; label-free inference, C4 gauge in scorer only. All failures penalized, no image exclusions.",
            "summary": {
                k: {"median": float(np.median(v)), "p95": float(np.quantile(v, 0.95))}
                for k, v in pooled.items()
            },
            "per_sample": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/models/uvdoc.pkl")
    )
    parser.add_argument("--data", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=50)
    main(parser.parse_args())
