"""Freeze the two projective arms, then use the unchanged common scorer."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.docres import PaperMaskPredictor
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from research.raw_v3_learning.predictor import sha256
from research.raw_v3_projective.predictor import ProjectiveGridPredictor
from scripts.compare_raw_v3_learning import BASE, DATASETS, score, store_map


def freeze_method(source, baseline, output, photo, name, predictor, render):
    directory = output / source["id"] / name
    failure, diagnostics, alignment = None, {}, "endpoints"
    started = time.perf_counter()
    if predictor is None:
        failure = source["methods"][name]["failure"]
        if failure is None:
            with np.load(
                baseline / source["id"] / name / "backward-map.npz", allow_pickle=False
            ) as saved:
                grid = saved["xy"].copy()
                alignment = str(saved["grid_alignment"])
    else:
        try:
            result = predictor.predict_frame(photo)
            grid = result["xy"]
            diagnostics = result["geometry_diagnostics"]
            torch.cuda.synchronize()
        except ValueError as exc:
            failure = str(exc)

    if failure is None:
        failure = store_map(directory, photo, grid, alignment, render)

    map_file = directory / "backward-map.npz"
    return {
        "failure": failure,
        "diagnostics": diagnostics,
        "seconds": time.perf_counter() - started,
        "map_file": (
            str(map_file.relative_to(output.parent)) if map_file.exists() else None
        ),
    }


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA inference required, no CPU fallback")

    torch.set_num_threads(2)
    model_path = Path("artifacts/models/uvdoc.pkl")
    mask_path = Path("artifacts/models/mbd.pkl")
    model = RGBGridPredictor(model_path, device="cuda")
    foreground = PaperMaskPredictor(mask_path, device="cuda")
    predictors = {"balanced": None, "framed": None}
    for suffix, multiple_views in (("fast", False), ("balanced", True)):
        predictors[f"projective-{suffix}"] = ProjectiveGridPredictor(
            model, foreground, multiple_views=multiple_views
        )

    args.output.mkdir(parents=True, exist_ok=False)
    protocol = Path("docs/raw-v3-projective-protocol.md")
    (args.output / "protocol.md").write_bytes(protocol.read_bytes())
    sources = {
        path: sha256(path)
        for path in (__file__, "research/raw_v3_projective/predictor.py", str(protocol))
    }
    rows = []
    for dataset in DATASETS:
        baseline = BASE / f"raw-production-{dataset}-v2"
        captures = json.loads((baseline / "report.json").read_text())["per_sample"]
        for source in captures:
            if sha256(source["image"]) != source["file_sha256"]:
                raise ValueError("Frozen original photograph changed")

            photo = read_rgb(source["image"])
            row = {
                key: source[key] for key in ("id", "image", "file_sha256", "source_hw")
            }
            render = dataset != "uvdoc" or source["id"] in {
                "00000",
                "00001",
                "00002",
                "00003",
            }
            methods = {
                name: freeze_method(
                    source,
                    baseline,
                    args.output / dataset,
                    photo,
                    name,
                    predictor,
                    render,
                )
                for name, predictor in predictors.items()
            }
            rows.append(dict(row, dataset=dataset, methods=methods))
            print(
                dataset,
                row["id"],
                {n: m["failure"] for n, m in methods.items()},
                flush=True,
            )

    if any(sha256(path) != digest for path, digest in sources.items()):
        raise ValueError("Projective inference/protocol source changed during freeze")

    files = {
        str(path.relative_to(args.output)): sha256(path)
        for path in sorted(args.output.rglob("*"))
        if path.is_file()
    }
    write_json(
        args.output / "freeze.json",
        {
            "complete": True,
            "references_opened": False,
            "chart": "fixed native chart; no label-dependent rotation/reflection",
            "checkpoints": {
                name: {"checkpoint": str(path), "checkpoint_sha256": sha256(path)}
                for name, path in (("uvdoc", model_path), ("mbd", mask_path))
            },
            "sources_sha256": sources,
            "inference_source_sha256": sha256(__file__),
            "shared_scorer_sha256": sha256("scripts/compare_raw_v3_learning.py"),
            "per_sample": rows,
            "files_sha256": files,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    (freeze if args.action == "freeze" else score)(args)


if __name__ == "__main__":
    main()
