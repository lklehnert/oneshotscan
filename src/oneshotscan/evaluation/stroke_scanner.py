"""Evaluate the weight-free stroke scanner on the complete native development split."""

import argparse
import json
from pathlib import Path

from oneshotscan.evaluation.rgb_scanner import evaluate_rgb_scanner
from oneshotscan.pipeline.stroke_scanner import StrokeGeometryScanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boundary-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    scanner = StrokeGeometryScanner(use_strokes=not arguments.boundary_only)
    report = evaluate_rgb_scanner(
        scanner,
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
        resume=arguments.resume,
    )
    keys = (
        "captures",
        "accepted",
        "rejected",
        "map_error_source_px_all_captures",
        "all_source_replay_exact",
        "target",
    )
    print("RESULT", json.dumps({key: report[key] for key in keys}))


if __name__ == "__main__":
    main()
