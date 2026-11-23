"""Check the UVDoc replay and report paired differences to the shortlist."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import mean, median

SHORTLIST = ("classical", "chroma-global")
MEASURES = (
    "rgb_mae",
    "foreground_mae",
    "colored_mae",
    "paper_mae",
    "shadow_mae",
    "nonshadow_mae",
)


def check_replay(records, historical):
    old = {r["case"]: r for r in historical["real"]["uvdoc_registered_lighting"]}
    if set(old) != {r["case"] for r in records} or len(old) != 50 or len(records) != 50:
        raise ValueError("Expected the same fifty UVDoc cases")

    maximum_delta = 0.0
    for row in records:
        case = row["case"]
        previous = old[case]
        for key in ("blank_sha256", "scored_fraction"):
            if row[key] != previous[key]:
                raise ValueError(f"Changed UVDoc {key} for {case}")

        for arm in ("raw", *SHORTLIST):
            for key, expected in previous["scores"][arm].items():
                current = row["scores"][arm][key]
                if current is None or expected is None:
                    if current != expected:
                        raise ValueError(
                            f"Changed metric support for {case}/{arm}/{key}"
                        )
                    continue

                maximum_delta = max(maximum_delta, abs(current - expected))
                if not math.isclose(current, expected, abs_tol=1e-7, rel_tol=0):
                    raise ValueError(f"Changed baseline for {case}/{arm}/{key}")

    return maximum_delta


def differences(records, candidate, baseline, measure, *, by_document=False):
    deltas = []
    documents = defaultdict(list)
    for row in records:
        a = row["scores"][candidate].get(measure)
        b = row["scores"][baseline].get(measure)
        if a is None or b is None:
            continue

        case = row["case"]
        deltas.append({"case": case, "delta": a - b})
        if by_document:
            documents[case.rsplit("_", 1)[0]].append(a - b)

    if not deltas:
        return None

    deltas.sort(key=lambda r: r["delta"])
    values = [d["delta"] for d in deltas]
    result = {
        "mean": mean(values),
        "median": median(values),
        "wins": sum(v < -1e-7 for v in values),
        "losses": sum(v > 1e-7 for v in values),
        "pairs": len(values),
        "best": deltas[:3],
        "worst": deltas[-3:][::-1],
    }
    if by_document:
        result["filename_groups"] = {
            key: {"mean": mean(group), "pairs": len(group)}
            for key, group in documents.items()
        }

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--history", type=Path, default=Path("docs/data/raw-v4-methods/report.json")
    )
    args = parser.parse_args()
    data = json.loads(args.report.read_text())["datasets"]
    maximum_delta = check_replay(
        data["UVDoc"]["per_case"], json.loads(args.history.read_text())
    )
    with args.report.open("rb") as stream:
        report_sha256 = file_digest(stream, "sha256").hexdigest()

    paired = {}
    for name, dataset in data.items():
        records = dataset["per_case"]
        paired[name] = {}
        for baseline in SHORTLIST:
            paired[name][baseline] = {
                arm: {
                    measure: differences(
                        records, arm, baseline, measure, by_document=name == "Kligler"
                    )
                    for measure in MEASURES
                    if measure in records[0]["scores"][baseline]
                }
                for arm in dataset["macro"]
                if arm != baseline
            }

    print(
        json.dumps(
            {
                "report_sha256": report_sha256,
                "uvdoc_baseline_max_abs_delta": maximum_delta,
                "pairs": paired,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
