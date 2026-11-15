"""Freeze a source-only isolation selector using two immutable input archives."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import read_rgb, write_json
from research.raw_v3_learning.predictor import sha256
from research.raw_v4_localization.predictor import select_localized
from scripts.compare_raw_v3_learning import load_map, score, verify_freeze
from scripts.compare_raw_v4_boundary import overlay
from scripts.compare_raw_v4_geometry import persist


POSE = Path("artifacts/raw-v4-orientation/regression-v1")
MASKS = Path("artifacts/raw-v4-boundary/regression-v1")
PROTOCOL = Path("docs/raw-v4-localization-protocol.md")


def freeze(args):
    pose_receipt = verify_freeze(POSE)
    mask_receipt = verify_freeze(MASKS)
    identities = {}
    for receipt in (pose_receipt, mask_receipt):
        for path, digest in receipt["sources_sha256"].items():
            if sha256(path) != digest:
                raise ValueError(f"Upstream frozen inference source changed: {path}")

            identities[path] = digest

    for path in (__file__, str(PROTOCOL), "research/raw_v4_localization/predictor.py"):
        identities[path] = sha256(path)

    mask_rows = {(row["dataset"], row["id"]): row for row in mask_receipt["per_sample"]}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    records = []
    for row in pose_receipt["per_sample"]:
        mask_row = mask_rows[(row["dataset"], row["id"])]
        if row["file_sha256"] != mask_row["file_sha256"]:
            raise ValueError("Input archives refer to different original photographs")

        anchor, _ = load_map(POSE, row["methods"]["framed"])
        other_anchor, _ = load_map(MASKS, mask_row["methods"]["framed"])
        np.testing.assert_array_equal(anchor, other_anchor)
        candidate, _ = load_map(POSE, row["methods"]["oriented-balanced"])
        relative = Path(row["dataset"]) / row["id"]
        source_mask = MASKS / relative / "paper-mask.png"
        mask = cv2.imread(str(source_mask), cv2.IMREAD_GRAYSCALE)
        if mask is None or list(mask.shape) != row["source_hw"]:
            raise ValueError(
                "Predicted original-photo mask is missing or has changed dimensions"
            )

        result = select_localized(
            mask, anchor, candidate, row["methods"]["oriented-balanced"]["diagnostics"]
        )
        photo = read_rgb(row["image"])
        directory = args.output / relative
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "paper-mask.png").write_bytes(source_mask.read_bytes())
        render = row["dataset"] != "uvdoc" or row["id"] in {"00000", "00001"}
        methods = {}
        for name in ("balanced", "framed"):
            control = row["methods"][name]
            control_result = None
            if control["failure"] is None:
                grid, _ = load_map(POSE, control)
                control_result = {
                    "xy": grid,
                    "geometry_diagnostics": {"frozen_v2_control": True},
                }

            methods[name] = persist(
                args.output,
                directory / name,
                photo,
                control_result,
                control["failure"],
                render,
            )

        methods["localized"] = persist(
            args.output, directory / "localized", photo, result, None, render
        )
        if render:
            overlay(photo, mask, result["xy"], directory / "localized-overlay.png")

        record = {
            key: row[key]
            for key in ("id", "dataset", "image", "file_sha256", "source_hw")
        }
        record["methods"] = methods
        write_json(directory / "prediction-record.json", record)
        records.append(record)
        print(
            row["dataset"],
            row["id"],
            result["geometry_diagnostics"]["localization_rescue_used"],
            flush=True,
        )

    if any(sha256(path) != digest for path, digest in identities.items()):
        raise ValueError("Inference identities changed during localization freeze")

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
            "chart": "fixed predicted framed chart, no target-dependent registration",
            "sources_sha256": identities,
            "inference_source_sha256": sha256(__file__),
            "shared_scorer_sha256": sha256("scripts/compare_raw_v3_learning.py"),
            "checkpoints": pose_receipt["checkpoints"],
            "upstream_freezes_sha256": {
                str(path): sha256(path / "freeze.json") for path in (POSE, MASKS)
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
    (freeze if args.action == "freeze" else score)(args)


if __name__ == "__main__":
    main()
