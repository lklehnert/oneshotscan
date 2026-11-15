"""Freeze all source-only geometry controls, then use the fixed v3 scorer."""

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
from research.raw_v4_geometry.predictor import GeometryControls
from scripts.compare_raw_v3_learning import BASE, DATASETS, score, store_map


ARMS = ("oriented-balanced", "rotation-gated", "iterative-framed")
PROTOCOL = Path("docs/raw-v4-geometry-protocol.md")


def persist(output, directory, photo, result, failure, render):
    diagnostics = {} if result is None else result.get("geometry_diagnostics", {})
    if result is not None:
        failure = store_map(directory, photo, result["xy"], "endpoints", render)
        if "proposal" in result:
            np.savez_compressed(directory / "raw-proposal.npz", xy=result["proposal"])

    map_file = directory / "backward-map.npz"
    return {
        "failure": failure,
        "diagnostics": diagnostics,
        "map_file": str(map_file.relative_to(output)) if map_file.exists() else None,
    }


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA required; no CPU inference fallback")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    model_path = Path("artifacts/models/uvdoc.pkl")
    mask_path = Path("artifacts/models/mbd.pkl")
    model = RGBGridPredictor(model_path, device="cuda")
    mask = PaperMaskPredictor(mask_path, device="cuda")
    controls = GeometryControls(model, mask)
    sources = {
        path: sha256(path)
        for path in (
            __file__,
            str(PROTOCOL),
            "research/raw_v4_geometry/predictor.py",
            "src/oneshotscan/geometry/framed_grid.py",
            "src/oneshotscan/geometry/equivariant_grid.py",
            "src/oneshotscan/geometry/rgb_grid.py",
            "src/oneshotscan/geometry/docres.py",
            "src/oneshotscan/pipeline/raw_scan.py",
            "scripts/compare_raw_v3_learning.py",
        )
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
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
            render = dataset != "uvdoc" or source["id"] in {"00000", "00001"}
            methods = {}
            for name in ("balanced", "framed"):
                failure = source["methods"][name]["failure"]
                directory = args.output / dataset / source["id"] / name
                if failure is None:
                    with np.load(
                        baseline / source["id"] / name / "backward-map.npz",
                        allow_pickle=False,
                    ) as saved:
                        failure = store_map(
                            directory,
                            photo,
                            saved["xy"],
                            str(saved["grid_alignment"]),
                            render,
                        )
                map_file = directory / "backward-map.npz"
                methods[name] = {
                    "failure": failure,
                    "diagnostics": {"frozen_v2_control": True},
                    "map_file": (
                        str(map_file.relative_to(args.output))
                        if map_file.exists()
                        else None
                    ),
                }

            started = time.perf_counter()
            failure = None
            try:
                variants = controls.predict_variants(photo)
                torch.cuda.synchronize()
            except ValueError as exc:
                variants, failure = {}, str(exc)

            for name in ARMS:
                methods[name] = persist(
                    args.output,
                    args.output / dataset / source["id"] / name,
                    photo,
                    variants.get(name),
                    failure,
                    render,
                )

            rows.append(dict(row, dataset=dataset, methods=methods))
            print(
                dataset,
                row["id"],
                round(time.perf_counter() - started, 3),
                {name: entry["failure"] for name, entry in methods.items()},
                flush=True,
            )

    if any(sha256(path) != digest for path, digest in sources.items()):
        raise ValueError("Frozen source/protocol changed during inference")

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
            "chart": "fixed native chart; alignment to predicted anchor only",
            "sources_sha256": sources,
            "inference_source_sha256": sha256(__file__),
            "shared_scorer_sha256": sha256("scripts/compare_raw_v3_learning.py"),
            "checkpoints": {
                name: {"checkpoint": str(path), "checkpoint_sha256": sha256(path)}
                for name, path in (("uvdoc", model_path), ("mbd", mask_path))
            },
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
    torch.set_num_threads(2)
    (freeze if args.action == "freeze" else score)(args)


if __name__ == "__main__":
    main()
