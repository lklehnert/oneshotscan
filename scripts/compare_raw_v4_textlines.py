"""Offline CPU freeze of measured text-baseline geometry; no OCR texture output."""

import argparse
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import torch

from oneshotscan.data.io import read_rgb, write_json
from research.raw_v3_learning.predictor import sha256
from research.raw_v4_textlines.ocr import TESSDATA_DIRECTORY
from research.raw_v4_textlines.refine import refine
from scripts.compare_raw_v3_learning import load_map, score, verify_freeze
from scripts.compare_raw_v4_geometry import persist


INPUT = Path("artifacts/raw-v4-orientation/regression-v1")
PROTOCOL = Path("docs/raw-v4-textlines-protocol.md")


def freeze(args):
    executable = shutil.which("tesseract")
    if executable is None:
        raise RuntimeError("Install the documented offline Tesseract engine first")

    engine = Path(executable).resolve()
    trained_data = Path(TESSDATA_DIRECTORY) / "eng.traineddata"
    tool_files = {str(path): sha256(path) for path in (engine, trained_data)}
    tool_version = subprocess.check_output(
        [str(engine), "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
    ).splitlines()[0]
    upstream = verify_freeze(INPUT)
    identities = dict(upstream["sources_sha256"])
    for path, digest in identities.items():
        if sha256(path) != digest:
            raise ValueError("Frozen upstream inference source changed")

    paths = [__file__, str(PROTOCOL)]
    paths.extend(
        str(path) for path in sorted(Path("research/raw_v4_textlines").glob("*.py"))
    )
    identities.update({path: sha256(path) for path in paths})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    records = []
    for row in upstream["per_sample"]:
        photo = read_rgb(row["image"])
        directory = args.output / row["dataset"] / row["id"]
        directory.mkdir(parents=True, exist_ok=False)
        render = row["dataset"] != "uvdoc" or row["id"] in {"00000", "00001"}
        methods = {}
        anchor = None
        for name in ("balanced", "framed"):
            control = row["methods"][name]
            control_result = None
            if control["failure"] is None:
                grid, alignment = load_map(INPUT, control)
                if alignment != "endpoints":
                    raise ValueError("Textline protocol requires an endpoint anchor")

                control_result = {
                    "xy": grid,
                    "geometry_diagnostics": {"frozen_v2_control": True},
                }
                if name == "framed":
                    anchor = grid

            methods[name] = persist(
                args.output,
                directory / name,
                photo,
                control_result,
                control["failure"],
                render,
            )

        result, failure = None, None
        if anchor is None:
            failure = "Frozen framed anchor unavailable"
        else:
            result = refine(photo, anchor)

        methods["textline-framed"] = persist(
            args.output, directory / "textline-framed", photo, result, failure, render
        )
        if result is not None:
            np.savez_compressed(
                directory / "measured-lines.npz", **result["observations"]
            )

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
            methods["textline-framed"]["diagnostics"],
            flush=True,
        )

    if any(
        sha256(path) != digest for path, digest in {**identities, **tool_files}.items()
    ):
        raise ValueError(
            "OCR tools, protocol or inference source changed during freeze"
        )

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
            "chart": "unchanged v2 framed chart; OCR orientation changes analysis only",
            "sources_sha256": identities,
            "inference_source_sha256": sha256(__file__),
            "shared_scorer_sha256": sha256("scripts/compare_raw_v3_learning.py"),
            "tools_sha256": tool_files,
            "tesseract_version": tool_version,
            "checkpoints": upstream["checkpoints"],
            "upstream_freeze_sha256": sha256(INPUT / "freeze.json"),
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
