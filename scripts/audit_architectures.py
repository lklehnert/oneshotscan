"""Compare actual checkpoints and saved raw/final maps in an exported gallery."""

import argparse
import json
from pathlib import Path

from oneshotscan.evaluation.architecture_audit import audit_architectures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    arguments = parser.parse_args()
    report = audit_architectures(**vars(arguments))
    summary = {
        "models": len(report["models"]),
        "pairs": len(report["pairs"]),
        "cases": len(report["input_rgb_sha256"]),
        "embedded_coarse_matches": report["embedded_coarse_matches"],
        "pending": report["pending"],
        "output": str(arguments.output),
        "qualifies_end_to_end_target": False,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
