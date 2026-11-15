"""Freeze/save RGB-only predictions before opening any evaluation references.

Compares v1, simple consensus, learned framing, their combination and DocRes.
UVDoc labels measure native mapping error; WarpDoc has no dense geometry labels
and is intentionally only inferred here. Its paired-image scorer is separate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.io import load_mat_array, read_rgb, write_json, write_rgb
from oneshotscan.geometry.docres import DocResPredictor, PaperMaskPredictor
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.geometry.framed_grid import FramedGridPredictor
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from oneshotscan.pipeline.raw_scan import (
    check_grid,
    output_size,
    render_raw,
    sample_grid,
    save_raw_scan,
    source_digest,
)


def build_predictors(directory, device, names=None):
    names = names or ["v1", "flip4", "mask_crop", "mask_flip4", "docres"]
    needs_uvdoc = any(
        name not in {"docres", "docscanner", "docscanner_coarse"} for name in names
    )
    uvdoc = (
        RGBGridPredictor(directory / "uvdoc.pkl", device=device)
        if needs_uvdoc
        else None
    )
    foreground = (
        PaperMaskPredictor(directory / "mbd.pkl", device=device)
        if set(names)
        & {"mask_crop", "mask_flip4", "conservative", "agreement", "docres", "framed"}
        else None
    )
    factories = {
        "v1": lambda: uvdoc,
        "flip4": lambda: FramedGridPredictor(uvdoc),
        "balanced": lambda: FramedGridPredictor(uvdoc, safe_fallback=True),
        "framed": lambda: FramedGridPredictor(
            uvdoc, foreground=foreground, safe_fallback=True
        ),
        "mask_crop": lambda: FramedGridPredictor(
            uvdoc, foreground=foreground, multiple_views=False
        ),
        "mask_flip4": lambda: FramedGridPredictor(uvdoc, foreground=foreground),
        "conservative": lambda: FramedGridPredictor(
            uvdoc, foreground=foreground, conservative=True, safe_fallback=True
        ),
        "agreement": lambda: FramedGridPredictor(
            uvdoc, foreground=foreground, localization_gate=True, safe_fallback=True
        ),
        "docres": lambda: DocResPredictor(
            directory / "docres.pkl",
            directory / "mbd.pkl",
            device=device,
            foreground=foreground,
        ),
    }
    if set(names) & {"docscanner", "docscanner_coarse"}:
        # Research-only, separately licensed; never imported by the installed CLI.
        from research.docscanner.adapter import DocScannerPredictor

        scanner = DocScannerPredictor(directory, device=device)
        factories["docscanner"] = lambda: scanner
        factories["docscanner_coarse"] = lambda: scanner.coarse()
    return {name: factories[name]() for name in names}


def stats(values):
    return {"median": float(np.median(values)), "p95": float(np.quantile(values, 0.95))}


def score_uvdoc(root, output, records, methods):
    pooled = {name: [] for name in methods}
    for record in records:
        identifier = record["id"]
        metadata = json.loads(
            (root / "metadata_sample" / (identifier + ".json")).read_text()
        )
        reference = load_mat_array(
            root / "grid2d" / (metadata["geom_name"] + ".mat"), "grid2d"
        )[::2, ::2]
        uv = uv_lattice(reference.shape[:2])
        h, w = record["source_hw"]
        penalty = float(np.hypot(h, w))
        scores, arrays = {}, {}
        for name in methods:
            inference = record["methods"][name]
            if inference["failure"] is not None:
                error = np.full(reference.shape[:2], penalty)
            else:
                with np.load(
                    output / identifier / name / "backward-map.npz", allow_pickle=False
                ) as saved:
                    grid = saved["xy"]
                    alignment = str(saved["grid_alignment"])
                candidates = [
                    sample_grid(np.rot90(grid, k), uv, alignment=alignment)
                    for k in range(4)
                ]
                distances = [np.linalg.norm(x - reference, axis=-1) for x in candidates]
                turn = int(np.argmin([np.median(x) for x in distances]))
                xy, error = candidates[turn], distances[turn]
                error[
                    (xy[..., 0] < 0)
                    | (xy[..., 0] > w - 1)
                    | (xy[..., 1] < 0)
                    | (xy[..., 1] > h - 1)
                ] = penalty
                inference["metric_only_chart_turns"] = turn
            arrays[name] = error
            pooled[name].extend(error.ravel().tolist())
            scores[name] = stats(error)
        np.savez_compressed(output / identifier / "errors.npz", **arrays)
        record["scores_source_px"] = scores
    return {name: stats(values) for name, values in pooled.items()}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    models = build_predictors(args.models, args.device, args.methods)
    if args.dataset == "uvdoc":
        sources = [(f"{i:05d}", args.data / "img" / f"{i:05d}.png") for i in range(50)]
    elif args.dataset == "warpdoc":
        sources = [
            (path.parent.name + "-" + path.stem, path)
            for path in sorted((args.data / "image").glob("*/*.jpg"))
        ]
        if len(sources) != 12:
            raise ValueError("Expected the predeclared12-photo WarpDoc check")
    else:
        ids = ("08_00010_1", "08_00018_1", "10_00041_1")
        sources = [(i, args.data / (i + "-input.png")) for i in ids]
    records = []
    for identifier, path in sources:
        photo = read_rgb(path)
        record = {
            "id": identifier,
            "image": str(path),
            "source_hw": list(photo.shape[:2]),
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "methods": {},
        }
        for name, predictor in models.items():
            start = time.perf_counter()
            failure = None
            geometry = {}
            try:
                prediction = predictor.predict_frame(photo)
                xy = prediction["xy"]
                geometry = prediction.get("geometry_diagnostics", {})
                # Every prediction is frozen before labels or reference RGB are read.
                check_grid(xy)
                alignment = prediction.get("grid_alignment", "endpoints")
                hw = output_size(xy, long_edge=1200)
                directory = args.output / identifier / name
                image, valid = render_raw(photo, xy, hw, alignment=alignment)
                diagnostics = {
                    "backend": getattr(predictor, "backend", "published-uvdoc-raw-v1"),
                    "checkpoint_sha256": predictor.checkpoint_sha256,
                    "source_sha256": source_digest(photo),
                    "source_hw": list(photo.shape[:2]),
                    "output_hw": list(hw),
                    "grid_alignment": alignment,
                    "geometry": geometry,
                    "generated_texture": False,
                    "illumination_correction": False,
                    "photo_bounds_valid_fraction": float(valid.mean()),
                }
                save_raw_scan(
                    directory,
                    {
                        "xy": xy,
                        "image": image,
                        "valid": valid,
                        "diagnostics": diagnostics,
                    },
                )
            except ValueError as error:
                failure = str(error)
            elapsed = time.perf_counter() - start
            record["methods"][name] = {
                "failure": failure,
                "seconds_including_encoding": elapsed,
                "geometry": geometry,
            }
            print(identifier, name, "OK" if failure is None else failure, flush=True)
        records.append(record)
        write_json(args.output / "inference-progress.json", records)
    # Not even flat-reference RGB has been opened by this point.
    report = {
        "schema": "raw-geometry-model-comparison-v2",
        "dataset": args.dataset,
        "device": args.device,
        "input_contract": "RGB only; no references, aspect or camera in inference",
        "per_sample": records,
        "rejected": {
            name: sum(r["methods"][name]["failure"] is not None for r in records)
            for name in models
        },
    }
    if args.dataset == "uvdoc":
        report["data_note"] = (
            "Previously-used UVDoc development benchmark, composited appearance/real geometry. Not independent training-generalization evidence. All failures penalized. C4 material gauge only in scorer."
        )
        report["summary_source_px"] = score_uvdoc(
            args.data, args.output, records, models
        )
        print(report["summary_source_px"], flush=True)
    else:
        report["data_note"] = (
            "Inference only; no dense ground-truth mapping claims. Reference scoring is a separate action."
        )
    write_json(args.output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["uvdoc", "warpdoc", "native"], required=True
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[
            "v1",
            "flip4",
            "balanced",
            "framed",
            "mask_crop",
            "mask_flip4",
            "docres",
            "conservative",
            "agreement",
            "docscanner",
            "docscanner_coarse",
        ],
    )
    main(parser.parse_args())
