"""Freeze explicit page-boundary hypotheses, then run the unchanged scorer."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.docres import PaperMaskPredictor
from research.raw_v3_learning.predictor import sha256
from research.raw_v4_boundary.geometry import (
    boundary_variants,
    mask_agreement,
    perimeter,
)
from scripts.compare_raw_v3_learning import BASE, DATASETS, score
from scripts.compare_raw_v4_geometry import persist


PROTOCOL = Path("docs/raw-v4-boundary-protocol.md")
ARMS = ("boundary-coons", "boundary-model", "boundary-gated")


def source_identities():
    paths = [
        __file__,
        str(PROTOCOL),
        "research/raw_v4_boundary/geometry.py",
        "research/raw_v3_projective/predictor.py",
        "research/raw_v3_learning/predictor.py",
        "scripts/compare_raw_v4_geometry.py",
        "scripts/compare_raw_v3_learning.py",
        "src/oneshotscan/geometry/docres.py",
        "src/oneshotscan/pipeline/raw_scan.py",
        "src/oneshotscan/geometry/resample.py",
    ]
    paths.extend(
        str(path)
        for path in sorted(Path("src/oneshotscan/_vendor/docres").glob("*.py"))
    )
    return {path: sha256(path) for path in paths}


def overlay(photo, mask, xy, path):
    """Diagnostic only; colored borders are never sent to the raw renderer."""
    image = np.rint(np.clip(photo, 0, 1) * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (255, 30, 30), 3)
    if xy is not None:
        border = np.rint(perimeter(xy)).astype(np.int32)
        cv2.polylines(image, [border], True, (30, 255, 30), 3)
        for row in xy[::8]:
            cv2.polylines(
                image, [np.rint(row).astype(np.int32)], False, (40, 180, 255), 1
            )

    image = cv2.resize(image, (round(image.shape[1] * 900 / image.shape[0]), 900))
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write diagnostic overlay: {path}")


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA mask inference required; no CPU fallback")

    identities = source_identities()
    checkpoint = Path("artifacts/models/mbd.pkl")
    predictor = PaperMaskPredictor(checkpoint, device="cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    records = []
    for dataset in DATASETS:
        baseline = BASE / f"raw-production-{dataset}-v2"
        captures = json.loads((baseline / "report.json").read_text())["per_sample"]
        for source in captures:
            if sha256(source["image"]) != source["file_sha256"]:
                raise ValueError("Frozen source photograph changed")

            photo = read_rgb(source["image"])
            mask = predictor.predict(photo)
            torch.cuda.synchronize()
            directory = args.output / dataset / source["id"]
            directory.mkdir(parents=True, exist_ok=False)
            if not cv2.imwrite(str(directory / "paper-mask.png"), mask):
                raise OSError("Could not write predicted paper mask")

            render = dataset != "uvdoc" or source["id"] in {"00000", "00001"}
            controls, methods = {}, {}
            for name in ("balanced", "framed"):
                failure = source["methods"][name]["failure"]
                result = None
                if failure is None:
                    path = baseline / source["id"] / name / "backward-map.npz"
                    with np.load(path, allow_pickle=False) as saved:
                        if str(saved["grid_alignment"]) != "endpoints":
                            raise ValueError(
                                "This protocol requires exact endpoint v2 controls"
                            )

                        xy = saved["xy"].copy()

                    controls[name] = xy
                    result = {
                        "xy": xy,
                        "geometry_diagnostics": {
                            "frozen_v2_control": True,
                            "mask_agreement": mask_agreement(xy, mask),
                        },
                    }

                methods[name] = persist(
                    args.output, directory / name, photo, result, failure, render
                )
                if render:
                    overlay(
                        photo,
                        mask,
                        controls.get(name),
                        directory / f"{name}-overlay.png",
                    )

            variants, failure = {}, None
            try:
                if "framed" not in controls:
                    raise ValueError("Frozen v2 framed anchor is rejected")

                variants = boundary_variants(mask, controls["framed"])
            except ValueError as exc:
                failure = str(exc)

            for name in ARMS:
                result = variants.get(name)
                methods[name] = persist(
                    args.output, directory / name, photo, result, failure, render
                )
                if render:
                    overlay(
                        photo,
                        mask,
                        None if result is None else result["xy"],
                        directory / f"{name}-overlay.png",
                    )

            row = {
                key: source[key] for key in ("id", "image", "file_sha256", "source_hw")
            }
            row.update(dataset=dataset, methods=methods)
            write_json(directory / "prediction-record.json", row)
            records.append(row)
            print(
                dataset,
                source["id"],
                {name: method["failure"] for name, method in methods.items()},
                flush=True,
            )

    if source_identities() != identities:
        raise ValueError("Inference sources or protocol changed during freeze")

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
            "chart": "predicted framed anchor only; no reference-dependent registration",
            "sources_sha256": identities,
            "inference_source_sha256": sha256(__file__),
            "shared_scorer_sha256": sha256("scripts/compare_raw_v3_learning.py"),
            "checkpoints": {
                "mbd": {
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256(checkpoint),
                }
            },
            "per_sample": records,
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
