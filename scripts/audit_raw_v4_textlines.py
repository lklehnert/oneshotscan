"""Replay frozen textline geometry from retained ink measurements, not OCR text."""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from oneshotscan.data.io import read_rgb, write_json
from research.raw_v3_learning.predictor import sha256
from research.raw_v4_textlines.refine import refine
from scripts.compare_raw_v3_learning import load_map, verify_freeze
from scripts.compare_raw_v4_textlines import INPUT


def audit(output, report):
    if report.exists():
        raise FileExistsError(report)

    receipt = verify_freeze(output)
    upstream = verify_freeze(INPUT)
    identities = {**receipt["sources_sha256"], **receipt["tools_sha256"]}
    for path, digest in identities.items():
        if sha256(path) != digest:
            raise ValueError(f"Frozen inference source or OCR tool changed: {path}")

    originals = {(row["dataset"], row["id"]): row for row in upstream["per_sample"]}
    controls = decisions = declared_failures = proposals = 0
    accepted = []
    for row in receipt["per_sample"]:
        key = row["dataset"], row["id"]
        original = originals[key]
        anchor, _ = load_map(INPUT, original["methods"]["framed"])
        method = row["methods"]["textline-framed"]
        diagnostics = method["diagnostics"]
        measurement_path = output / row["dataset"] / row["id"] / "measured-lines.npz"
        with np.load(measurement_path, allow_pickle=False) as archive:
            measurements = {name: archive[name] for name in archive.files}

        # The original measurements and per-view word counts are fixed inputs.
        # This audits their downstream geometry, not OCR or segmentation accuracy.
        words = [[None] * view["confident_words"] for view in diagnostics["ocr_views"]]
        observations = tuple(
            measurements[name] for name in ("uv", "baseline_y", "groups")
        )
        with (
            patch("research.raw_v4_textlines.refine.recognize", side_effect=words),
            patch(
                "research.raw_v4_textlines.refine.observations",
                return_value=observations,
            ),
        ):
            expected = refine(read_rgb(row["image"]), anchor)

        actual, alignment = load_map(output, method)
        assert alignment == "endpoints" and method["failure"] is None
        np.testing.assert_array_equal(actual, expected["xy"])
        assert diagnostics == expected["geometry_diagnostics"]
        for name, values in expected["observations"].items():
            np.testing.assert_array_equal(measurements[name], values)

        if "proposal" in expected:
            proposal_path = (
                output
                / row["dataset"]
                / row["id"]
                / "textline-framed"
                / "raw-proposal.npz"
            )
            with np.load(proposal_path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["xy"], expected["proposal"])
            proposals += 1

        decisions += 1
        if diagnostics["used"]:
            accepted.append({"dataset": row["dataset"], "id": row["id"]})

        for name in ("balanced", "framed"):
            control = row["methods"][name]
            previous = original["methods"][name]
            assert control["failure"] == previous["failure"]
            if previous["failure"] is not None:
                assert control["map_file"] is None
                declared_failures += 1
                continue

            current, alignment = load_map(output, control)
            previous_map, previous_alignment = load_map(INPUT, previous)
            assert alignment == previous_alignment
            np.testing.assert_array_equal(current, previous_map)
            controls += 1

    result = {
        "complete": True,
        "freeze_sha256": sha256(output / "freeze.json"),
        "audit_source_sha256": sha256(__file__),
        "captures": decisions,
        "exact_geometry_and_diagnostic_replays_given_frozen_measurements": decisions,
        "exact_retained_proposals": proposals,
        "exact_v2_control_maps": controls,
        "same_declared_control_failures": declared_failures,
        "accepted": accepted,
        "sources_and_tools_match_freeze": True,
        "ocr_recognition_or_ink_measurement_accuracy_certified": False,
        "visual_inspection_certified": False,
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
