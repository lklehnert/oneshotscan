"""Recheck frozen map integrity, safety, exact fallback and original-RGB replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import cv2
import numpy as np
import scipy

from research.raw_v3_physical.fold_diagnostic import PHOTO, verify
from research.raw_v3_physical.line_bundle import cell_jacobians
from scripts.probe_raw_v3_physical import sha256, verify_freeze
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.pipeline.raw_scan import render_raw


def audit(args):
    _, records = verify_freeze(args.main)
    fold_receipt, _ = verify(SimpleNamespace(main=args.main, output=args.fold))
    report = json.loads((args.main / "report.json").read_text())
    counts, axis_reasons = Counter(), Counter()
    minimum_jacobian, minimum_ratio, maximum_movement = float("inf"), 1.0, 0.0
    for record in records:
        with np.load(args.main / record["prediction_file"], allow_pickle=False) as saved:
            baseline, refined, photo_hw = saved["baseline"], saved["refined"], saved["photo_hw"]
        counts[record["diagnostics"]["status"]] += 1
        axis_reasons.update(axis["reason"] for axis in record["diagnostics"].get("axes", []))
        if record["input_map_sha256"] is None:
            assert baseline.size == refined.size == 0
            continue
        with np.load(record["input_map"], allow_pickle=False) as original:
            assert np.array_equal(original["xy"], baseline)
        before, after = cell_jacobians(baseline), cell_jacobians(refined)
        assert after.min() > 0 and (after / before).min() >= 0.5
        minimum_jacobian = min(minimum_jacobian, float(after.min()))
        minimum_ratio = min(minimum_ratio, float((after / before).min()))
        maximum_movement = max(maximum_movement, float(np.linalg.norm(refined - baseline, axis=-1).max()))
        for arm in (0, -1):
            assert np.array_equal(refined[arm], baseline[arm])
            assert np.array_equal(refined[:, arm], baseline[:, arm])
        limit = photo_hw[::-1] - 1
        old_inside = ((baseline >= 0) & (baseline <= limit)).all(-1)
        new_inside = ((refined >= 0) & (refined <= limit)).all(-1)
        assert not (old_inside & ~new_inside).any()
        if record["diagnostics"]["status"] == "unchanged":
            assert np.array_equal(baseline, refined)
    # Replay both extra-arm frozen PNGs independently from the original photo.
    photo = read_rgb(PHOTO)
    replay = {}
    with np.load(args.fold / "maps.npz", allow_pickle=False) as saved:
        output_hw = saved["output_hw"]
        preview_hw = np.maximum(32, np.rint(output_hw * 1000 / output_hw.max())).astype(int)
        for arm in ("baseline", "refined"):
            image, _ = render_raw(photo, saved[arm], tuple(preview_hw))
            expected = np.rint(image * 255).astype(np.uint8)
            observed = np.rint(read_rgb(args.fold / (arm + "-original-sample.png")) * 255).astype(np.uint8)
            maximum_difference = int(np.abs(expected.astype(int) - observed.astype(int)).max())
            assert maximum_difference == 0
            replay[arm] = maximum_difference
        assert np.array_equal(saved["baseline"], saved["refined"]) == (
            fold_receipt["diagnostics"]["status"] == "unchanged"
        )
    # Confirm the unusually large balanced-native errors reproduce v2 itself.
    old_native = json.loads(Path("artifacts/raw-production-native-scores-v2/report.json").read_text())
    for old in old_native["per_sample"]:
        new = next(row for row in report["per_sample"] if row["dataset"] == "native" and row["id"] == old["id"])
        for key in ("median", "p95"):
            assert np.isclose(new["scores"]["baseline"][key], old["scores_source_px"]["balanced"][key], atol=1e-8)
    result = {
        "all_main_and_additional_frozen_source_input_photo_prediction_hashes_verified": True,
        "raw_input_xy_equal_for_all_available_64_maps": True,
        "status_counts_all_65": dict(counts), "axis_fallback_reasons": dict(axis_reasons),
        "minimum_valid_output_cell_jacobian_source_px_squared": minimum_jacobian,
        "minimum_output_to_input_cell_jacobian_ratio": minimum_ratio,
        "maximum_source_movement_px": maximum_movement,
        "all_valid_map_boundaries_exactly_preserved": True,
        "previously_supported_source_nodes_lost": 0,
        "extra_framed_preview_original_rgb_replay_max_uint8_difference": replay,
        "native_baseline_medians_and_p95_reproduce_archived_v2_scores": True,
        "warpdoc_captures_without_heldout_proxy_points": [
            row["id"] for row in report["per_sample"]
            if row["dataset"] == "warpdoc" and row["scores"]["baseline"]["count"] == 0
        ],
        "all_65_report_sha256": sha256(args.main / "report.json"),
        "fold_local_report_sha256": sha256(args.fold / "local-report.json"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "opencv": cv2.__version__},
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=Path("artifacts/raw-v3-physical/probe"))
    parser.add_argument("--fold", type=Path, default=Path("artifacts/raw-v3-physical/fold-framed"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/raw-v3-physical/audit.json"))
    audit(parser.parse_args())
