"""Replay every source-only rescue decision and both frozen v2 controls."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import write_json
from research.raw_v3_learning.predictor import sha256
from research.raw_v4_localization.predictor import select_localized
from scripts.compare_raw_v3_learning import load_map, verify_freeze
from scripts.compare_raw_v4_localization import MASKS, POSE


def audit(output, report):
    if report.exists():
        raise FileExistsError(report)

    receipt = verify_freeze(output)
    upstream = verify_freeze(POSE)
    verify_freeze(MASKS)
    for path, digest in receipt["sources_sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"Frozen inference source changed: {path}")

    originals = {(row["dataset"], row["id"]): row for row in upstream["per_sample"]}
    controls = decisions = declared_failures = 0
    rescues = []
    for row in receipt["per_sample"]:
        key = row["dataset"], row["id"]
        original = originals[key]
        anchor, _ = load_map(POSE, original["methods"]["framed"])
        candidate, _ = load_map(POSE, original["methods"]["oriented-balanced"])
        mask = cv2.imread(
            str(output / row["dataset"] / row["id"] / "paper-mask.png"), 0
        )
        if mask is None:
            raise ValueError(f"Missing predicted mask: {key}")

        expected = select_localized(
            mask,
            anchor,
            candidate,
            original["methods"]["oriented-balanced"]["diagnostics"],
        )
        method = row["methods"]["localized"]
        actual, alignment = load_map(output, method)
        assert alignment == "endpoints" and method["failure"] is None
        np.testing.assert_array_equal(actual, expected["xy"])
        assert method["diagnostics"] == expected["geometry_diagnostics"]
        decisions += 1
        if method["diagnostics"]["localization_rescue_used"]:
            rescues.append({"dataset": row["dataset"], "id": row["id"]})

        for name in ("balanced", "framed"):
            control = row["methods"][name]
            previous = original["methods"][name]
            assert control["failure"] == previous["failure"]
            if previous["failure"] is not None:
                assert control["map_file"] is None
                declared_failures += 1
                continue

            actual, alignment = load_map(output, control)
            previous_map, previous_alignment = load_map(POSE, previous)
            assert alignment == previous_alignment
            np.testing.assert_array_equal(actual, previous_map)
            controls += 1

    result = {
        "complete": True,
        "freeze_sha256": sha256(output / "freeze.json"),
        "audit_source_sha256": sha256(__file__),
        "captures": len(receipt["per_sample"]),
        "exact_selector_and_diagnostic_replays": decisions,
        "exact_v2_control_maps": controls,
        "same_declared_control_failures": declared_failures,
        "rescues": rescues,
        "sources_match_freeze": True,
        "visual_inspection_certified": False,
        "predicted_mask_is_ground_truth": False,
    }
    write_json(report, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    print(audit(args.output, args.report))


if __name__ == "__main__":
    main()
