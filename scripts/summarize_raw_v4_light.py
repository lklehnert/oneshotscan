"""Distil full illumination reports into versionable metrics and failure lists."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import write_json


METRICS = (
    "rgb_mae",
    "exposure_aligned_mae",
    "foreground_mae",
    "colored_mae",
    "shadow_mae",
    "nonshadow_mae",
    "crease_rgb_mae",
    "unshaded_rgb_mae",
    "changed_rgb_mae",
    "unchanged_rgb_mae",
    "delta_log_mae",
    "new_saturation",
)


def summarize_cases(records, section, arms, baseline):
    summary = {}
    for arm in arms:
        cases = {
            row["case"]: row[section][arm]
            for row in records
            if arm in row.get(section, {})
        }
        if not cases:
            continue

        stats = {}
        for metric in METRICS:
            values = [
                row[metric] for row in cases.values() if row.get(metric) is not None
            ]
            if values:
                stats[metric] = {
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "p95": float(np.quantile(values, 0.95)),
                }

        ranked = sorted(
            ((case, row["rgb_mae"]) for case, row in cases.items()),
            key=lambda pair: (-pair[1], pair[0]),
        )
        stats["worst_rgb_mae"] = ranked[:5]
        if baseline != arm:
            deltas = []
            for row in records:
                reference = row.get(section, {}).get(baseline)
                if row["case"] in cases and reference is not None:
                    case = row["case"]
                    deltas.append((case, cases[case]["rgb_mae"] - reference["rgb_mae"]))

            stats["rgb_mae_above_baseline"] = sum(delta > 0.001 for _, delta in deltas)
            stats["largest_regressions"] = sorted(
                (item for item in deltas if item[1] > 0.001),
                key=lambda pair: (-pair[1], pair[0]),
            )[:5]

        summary[arm] = stats

    return summary


def compact(path, arms, baseline):
    raw = path.read_bytes()
    data = json.loads(raw)
    rows = data["per_case"]
    profiles = sorted({row["profile"] for row in rows if "profile" in row})
    result = {
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "split": data.get("split"),
        "evaluation": data.get("evaluation"),
        "weights": data["weights"],
        "options": data.get("options"),
        "n": len(rows),
        "baseline": baseline,
    }
    if profiles:
        result["profiles"] = {
            profile: summarize_cases(
                [row for row in rows if row.get("profile") == profile],
                "scores",
                arms,
                baseline,
            )
            for profile in profiles
        }

    # Differential cases have repeats (one per injected profile); their
    # profile-level summaries must not be replaced by last-write-wins rows.
    if len({row["case"] for row in rows}) == len(rows):
        result["scores"] = summarize_cases(rows, "scores", arms, baseline)

    result["clean"] = summarize_cases(rows, "clean", arms, baseline)
    result["light_field"] = {
        arm: data["light_field"][arm]
        for arm in arms
        if arm in data.get("light_field", {})
    }
    # Archives without a reflectance target can still report the magnitude
    # and provenance of the requested field, not its restoration accuracy.
    if data.get("split") == "warpdoc" and all("gain_p90" in row for row in rows):
        result["requested_log_gain_p90_by_case"] = {
            row["case"]: {
                "source_sha256": row["source_sha256"],
                "p90": {
                    arm: row["gain_p90"][arm] for arm in arms if arm in row["gain_p90"]
                },
            }
            for row in rows
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--arms", required=True, nargs="+")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.baseline not in args.arms:
        parser.error("The baseline must be one of the selected arms")

    reports = [compact(path, args.arms, args.baseline) for path in args.reports]
    write_json(args.output, {"schema": 1, "reports": reports})


if __name__ == "__main__":
    main()
