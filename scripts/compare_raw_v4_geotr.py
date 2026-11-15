"""Freeze original DocTr geometry and two v2 controls before unchanged scoring."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.rgb_grid import RGBGridPredictor, UPSTREAM_CHECKPOINT_SHA256
from research.geo_transformer_v4.checkpoint import sha256
from research.geo_transformer_v4.predictor import (
    GeoTrPredictor,
    align_to_predicted_anchor,
)
from scripts.compare_raw_v3_learning import BASE, DATASETS, score, store_map


PROTOCOL = Path("docs/raw-v4-geotr-protocol.md")
ARMS = ("geotr", "geotr-uvdoc-chart")


def source_identities():
    paths = [
        Path(__file__),
        PROTOCOL,
        Path("src/oneshotscan/geometry/rgb_grid.py"),
        Path("src/oneshotscan/pipeline/raw_scan.py"),
        Path("src/oneshotscan/geometry/resample.py"),
        Path("src/oneshotscan/geometry/equivariant_grid.py"),
        Path("src/oneshotscan/_vendor/uvdoc.py"),
        Path("src/oneshotscan/_vendor/LICENSE-UVDoc.txt"),
        Path("src/oneshotscan/data/io.py"),
        Path("src/oneshotscan/evaluation/paired_geometry.py"),
        Path("scripts/compare_raw_v3_learning.py"),
    ]
    paths.extend(Path("research/geo_transformer_v4").rglob("*.py"))
    paths.extend(Path("research/geo_transformer_v4").glob("*.md"))

    return {str(path): sha256(path) for path in sorted(paths)}


def persist(output, directory, photo, prediction, failure, render):
    if prediction is not None:
        grid = prediction["xy"]
        try:
            failure = store_map(directory, photo, grid, "endpoints", render)
        except ValueError as exc:
            # Canvas/render validation errors also retain the proposed map.
            failure = str(exc)
            directory.mkdir(parents=True, exist_ok=True)
            if not (directory / "backward-map.npz").exists():
                np.savez_compressed(
                    directory / "backward-map.npz",
                    xy=grid,
                    output_hw=np.asarray((0, 0)),
                    grid_alignment="endpoints",
                )

    path = directory / "backward-map.npz"
    return {
        "failure": failure,
        "map_file": str(path.relative_to(output)) if path.exists() else None,
        "diagnostics": {} if prediction is None else prediction.get("diagnostics", {}),
    }


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA required; no CPU inference fallback")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    probe = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    product = probe @ probe.T
    torch.cuda.synchronize()
    if product.device.type != "cuda" or product[0, 0].item() != 14:
        raise RuntimeError("Actual CUDA matrix multiplication preflight failed")

    sources = source_identities()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    write_json(args.output / "source-freeze.json", sources)
    predictor = GeoTrPredictor(device="cuda")
    anchor_path = Path("artifacts/models/uvdoc.pkl")
    anchor = RGBGridPredictor(anchor_path, device="cuda")
    checkpoints = {
        **predictor.receipts,
        "predicted_chart_anchor": {
            "checkpoint": str(anchor_path),
            "checkpoint_sha256": UPSTREAM_CHECKPOINT_SHA256,
        },
    }
    write_json(args.output / "checkpoints-before-inference.json", checkpoints)

    records = []
    for dataset in DATASETS:
        baseline = BASE / f"raw-production-{dataset}-v2"
        sources_report = json.loads((baseline / "report.json").read_text())
        for source in sources_report["per_sample"]:
            if sha256(source["image"]) != source["file_sha256"]:
                raise ValueError("Previously frozen original photograph changed")

            photo = read_rgb(source["image"])
            # read_rgb transports decoded bytes as float32/255. This exact
            # round trip restores all 256 byte values for upstream preprocessing.
            original_rgb8 = np.rint(photo * 255).astype(np.uint8)
            row = {
                key: source[key] for key in ("id", "image", "file_sha256", "source_hw")
            }
            row.update(dataset=dataset, methods={})
            render = dataset != "uvdoc" or source["id"] in {
                "00000",
                "00001",
                "00002",
                "00003",
            }
            for name in ("balanced", "framed"):
                method = source["methods"][name]
                directory = args.output / dataset / source["id"] / name
                start = time.perf_counter()
                failure = method["failure"]
                if failure is None:
                    with np.load(
                        baseline / source["id"] / name / "backward-map.npz",
                        allow_pickle=False,
                    ) as saved:
                        grid, alignment = saved["xy"].copy(), str(
                            saved["grid_alignment"]
                        )
                    failure = store_map(directory, photo, grid, alignment, render)

                path = directory / "backward-map.npz"
                row["methods"][name] = {
                    "failure": failure,
                    "seconds": time.perf_counter() - start,
                    "map_file": (
                        str(path.relative_to(args.output)) if path.exists() else None
                    ),
                }

            start = time.perf_counter()
            prediction, failure = None, None
            try:
                prediction = predictor.predict_frame(original_rgb8)
                torch.cuda.synchronize()
            except ValueError as exc:
                failure = str(exc)

            seconds = time.perf_counter() - start
            directory = args.output / dataset / source["id"] / "geotr"
            row["methods"]["geotr"] = {
                **persist(args.output, directory, photo, prediction, failure, render),
                "seconds": seconds,
            }
            if prediction is not None:
                np.savez_compressed(
                    directory / "analysis-map.npz", xy=prediction["analysis_xy"]
                )

            aligned, alignment_failure = None, failure
            start = time.perf_counter()
            if prediction is not None:
                try:
                    anchor_prediction = anchor.predict_frame(photo)
                    grid, diagnostic = align_to_predicted_anchor(
                        prediction["xy"],
                        anchor_prediction["xy"],
                        anchor_prediction.get("grid_alignment", "endpoints"),
                    )
                    aligned = {
                        "xy": grid,
                        "diagnostics": {**prediction["diagnostics"], **diagnostic},
                    }
                    torch.cuda.synchronize()
                except ValueError as exc:
                    alignment_failure = str(exc)

            directory = args.output / dataset / source["id"] / "geotr-uvdoc-chart"
            row["methods"]["geotr-uvdoc-chart"] = {
                **persist(
                    args.output, directory, photo, aligned, alignment_failure, render
                ),
                "seconds": seconds + time.perf_counter() - start,
            }
            records.append(row)
            print(
                dataset,
                source["id"],
                {key: value["failure"] for key, value in row["methods"].items()},
                flush=True,
            )

    if source_identities() != sources:
        raise ValueError("Frozen inference/protocol sources changed during prediction")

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
            "chart": "fixed native chart; separate disclosed predicted-anchor registration; no reference-dependent C4",
            "checkpoints": checkpoints,
            "per_sample": records,
            "files_sha256": files,
            "inference_source_sha256": sha256(__file__),
            "predictor_source_sha256": sha256(
                "research/geo_transformer_v4/predictor.py"
            ),
            "cuda": {
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0),
                "matmul": product.cpu().tolist(),
            },
        },
    )


def score_frozen(args):
    expected = json.loads((args.output / "source-freeze.json").read_text())
    if source_identities() != expected:
        raise ValueError("Frozen source/protocol identities changed before scoring")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    score(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/raw-v4-geotr/regression-v1")
    )
    arguments = parser.parse_args()
    (freeze if arguments.action == "freeze" else score_frozen)(arguments)
