"""Freeze residual/robustness arms on all65 consumed captures before scoring.

The scorer and original-RGB renderer are the same as the earlier controls.
Training sources and the completed earlier regression archive are not modified.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.docres import PaperMaskPredictor
from oneshotscan.geometry.framed_grid import FramedGridPredictor
from oneshotscan.geometry.rgb_grid import UPSTREAM_CHECKPOINT_SHA256
from research.raw_v3_learning.predictor import MANIFEST_SHA256, SELECTION_SHA256, sha256
from scripts.compare_raw_v3_learning import BASE, DATASETS, score, store_map


def selected_residual(directory):
    """Independently recompute the global rule, including rejected raw proposals."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "steps": 2000,
        "eval_every": 250,
        "batch_size": 4,
        "seed": 20261115,
        "lr": 1e-4,
        "manifest_sha256": MANIFEST_SHA256,
        "selection_sha256": SELECTION_SHA256,
        "anchor_sha256": UPSTREAM_CHECKPOINT_SHA256,
        "chart": "fixed native material chart; endpoints; no C4 selection",
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Residual training configuration/data mismatch")

    for filename, digest in config["sources"].items():
        if sha256(filename) != digest:
            raise ValueError(f"Frozen residual source changed: {filename}")

    observations, ids = [], None
    for step in range(0, 2001, 250):
        development = directory / f"development-{step:05d}"
        report = json.loads((development / "report.json").read_text())
        receipt = json.loads((development / "receipt.json").read_text())
        captures = report["per_capture"]
        current_ids = [capture["id"] for capture in captures]
        if report["step"] != step or len(captures) != 64 or len(set(current_ids)) != 64:
            raise ValueError("Missing residual development interval/capture")

        if ids is not None and current_ids != ids:
            raise ValueError("Residual development identities/order changed")

        ids = current_ids
        if (
            sha256(development / "predictions.npz") != receipt["predictions_sha256"]
            or sha256(development / "errors.npz") != report["errors_sha256"]
            or receipt["ids"] != ids
        ):
            raise ValueError("Residual frozen predictions/errors changed")

        penalty = float(np.hypot(712, 488))
        values = [
            penalty if capture["raw_rejection"] else capture["median_px"]
            for capture in captures
        ]
        value = float(np.mean(values))
        if not np.isfinite(value) or not np.isclose(
            value, report["selection_score"], rtol=0, atol=1e-10
        ):
            raise ValueError("Residual selection score disagrees with capture evidence")

        observations.append({"step": step, "score": value})

    winner = min(observations, key=lambda item: item["score"])
    complete = json.loads((directory / "completed.json").read_text())
    if (
        complete["step"] != 2000
        or not complete["sources_unchanged"]
        or complete["best"] != winner
        or complete["selected_checkpoint"] != f"step-{winner['step']:05d}.pt"
    ):
        raise ValueError("Residual completion disagrees with global selection")

    path = directory / complete["selected_checkpoint"]
    digest = sha256(path)
    sidecar = json.loads(path.with_suffix(".sha256.json").read_text())
    if digest != complete["selected_sha256"] or digest != sidecar["sha256"]:
        raise ValueError("Globally selected residual checkpoint changed")

    unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if unsafe:
        raise ValueError(f"Unsafe residual checkpoint globals: {unsafe}")

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["config"] != config or payload["step"] != winner["step"]:
        raise ValueError("Residual checkpoint payload/receipt mismatch")

    return path, {
        "checkpoint": str(path),
        "checkpoint_sha256": digest,
        "config_sha256": sha256(directory / "config.json"),
        "selection": winner,
        "unsafe_globals": unsafe,
        "weights_only": True,
    }


class OriginalBytesResidual:
    """Bridge existing float-RGB wrappers to the residual's original-byte API."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.checkpoint_sha256 = predictor.checkpoint_sha256

    def predict_frame(self, photo):
        photo = np.asarray(photo)
        if photo.dtype != np.uint8:
            if not np.isfinite(photo).all() or photo.min() < 0 or photo.max() > 1:
                raise ValueError(
                    "Expected original uint8 or losslessly decoded float RGB"
                )

            photo = np.rint(photo * 255).astype(np.uint8)

        return self.predictor.predict_frame(photo)


def load_predictors(kind, training):
    foreground = PaperMaskPredictor("artifacts/models/mbd.pkl", device="cuda")
    if kind == "residual":
        from research.raw_v3_residual.predictor import ResidualPredictor

        path, receipt = selected_residual(training)
        model = OriginalBytesResidual(ResidualPredictor(path, device="cuda"))
    else:
        from research.raw_v3_robust.predictor import RobustGridPredictor

        model = RobustGridPredictor(training, device="cuda")
        receipt = model.receipt

    return {
        f"{kind}-fast": model,
        f"{kind}-balanced": FramedGridPredictor(model, safe_fallback=True),
        f"{kind}-framed": FramedGridPredictor(
            model, foreground=foreground, safe_fallback=True
        ),
    }, {kind: receipt}


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA inference required; no CPU fallback")

    torch.set_num_threads(2)
    predictors, receipts = load_predictors(args.kind, args.training)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for dataset in DATASETS:
        baseline = BASE / f"raw-production-{dataset}-v2"
        sources = json.loads((baseline / "report.json").read_text())["per_sample"]
        for source in sources:
            if sha256(source["image"]) != source["file_sha256"]:
                raise ValueError("Previously frozen source photograph changed")

            photo = read_rgb(source["image"])
            identifier = source["id"]
            row = {
                key: source[key] for key in ("id", "image", "file_sha256", "source_hw")
            }
            row.update(dataset=dataset, methods={})
            render = dataset != "uvdoc" or identifier in {
                "00000",
                "00001",
                "00002",
                "00003",
            }
            for name in ("balanced", "framed", *predictors):
                directory = args.output / dataset / identifier / name
                failure, diagnostics, alignment = None, {}, "endpoints"
                clock = time.perf_counter()
                if name in {"balanced", "framed"}:
                    failure = source["methods"][name]["failure"]
                    if failure is None:
                        with np.load(
                            baseline / identifier / name / "backward-map.npz",
                            allow_pickle=False,
                        ) as saved:
                            grid = saved["xy"].copy()
                            alignment = str(saved["grid_alignment"])
                else:
                    try:
                        prediction = predictors[name].predict_frame(photo)
                        grid = prediction["xy"]
                        alignment = prediction.get("grid_alignment", "endpoints")
                        diagnostics = prediction.get(
                            "diagnostics", prediction.get("geometry_diagnostics", {})
                        )
                        torch.cuda.synchronize()
                    except ValueError as exc:
                        failure = str(exc)

                if failure is None:
                    failure = store_map(directory, photo, grid, alignment, render)

                map_file = directory / "backward-map.npz"
                row["methods"][name] = {
                    "failure": failure,
                    "seconds": time.perf_counter() - clock,
                    "diagnostics": diagnostics,
                    "map_file": (
                        str(map_file.relative_to(args.output))
                        if map_file.exists()
                        else None
                    ),
                }

            rows.append(row)
            print(
                dataset,
                identifier,
                {n: m["failure"] for n, m in row["methods"].items()},
                flush=True,
            )

    protocol = Path(f"docs/raw-v3-{args.kind}-protocol.md")
    (args.output / "protocol.md").write_bytes(protocol.read_bytes())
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
            "checkpoints": receipts,
            "per_sample": rows,
            "files_sha256": files,
            "inference_source_sha256": sha256(__file__),
            "shared_scorer_sha256": sha256("scripts/compare_raw_v3_learning.py"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("--kind", choices=("residual", "robust"), required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (freeze if args.action == "freeze" else score)(args)


if __name__ == "__main__":
    main()
