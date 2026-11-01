"""Audit training-only physical re-renders without making scanner accuracy claims."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np

from oneshotscan.data.physical_rebend import PhysicalBendPairs
from oneshotscan.data.rgb_data import RGBPages


def file_hash(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def audit(manifest, output, *, edge=640, seed=10931, limit=None):
    """Force one rendered geometry per capture in each matched training arm."""
    output = Path(output)

    if output.exists():
        raise ValueError("Inspect existing audit output before starting another audit")

    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Audit capture limit must be a positive integer")

    cv2.setNumThreads(1)
    pages = RGBPages(manifest, "train", seed=seed)
    output.mkdir(parents=True)
    regimes = {
        regime: PhysicalBendPairs(pages, edge=edge, seed=seed, geometry_regime=regime)
        for regime in ("flat-render", "physical-bend")
    }
    indices = list(range(len(pages)))

    if limit is not None:
        indices = indices[:limit]

    counts = Counter()
    failures = []
    timings = []
    started = time.perf_counter()

    with (output / "records.jsonl").open("x") as journal:
        for ordinal, index in enumerate(indices):
            pairs = regimes["physical-bend"]
            step = next(
                candidate
                for candidate in range(100)
                if pairs.rng(index, candidate, 211).random() >= 0.5
            )
            entry = pages.entries[index]

            for regime, pairs in regimes.items():
                record = {
                    "id": entry["id"],
                    "source_dataset": entry["source_dataset"],
                    "regime": regime,
                    "render_seed_step": step,
                }
                render_started = time.perf_counter()

                try:
                    rendered = pairs.pair(index, step, intervene=False)
                    rgb = rendered["rgb"]
                    target = rendered["xy_unit"]

                    if (
                        rendered["geometry_view"] != regime
                        or not np.isfinite(rgb).all()
                        or not np.isfinite(target).all()
                        or rgb.min() < 0
                        or rgb.max() > 1
                        or target.min() <= 0
                        or target.max() >= 1
                    ):
                        raise ValueError(
                            "Rendered pixels or labels have invalid support"
                        )

                except ValueError as error:
                    record.update(status="failed", reason=str(error))
                    failures.append(record.copy())
                else:
                    counts[f"{regime}/{entry['source_dataset']}"] += 1
                    record.update(
                        status="ok",
                        rendered_page_pixels=rendered["rendered_page_pixels"],
                        target_min=float(target.min()),
                        target_max=float(target.max()),
                        log_aspect=rendered["log_aspect"],
                        rendered_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                        target_sha256=hashlib.sha256(target.tobytes()).hexdigest(),
                    )

                record["wall_seconds"] = time.perf_counter() - render_started
                timings.append(record["wall_seconds"])
                journal.write(json.dumps(record) + "\n")
                journal.flush()

            if (ordinal + 1) % 100 == 0 or ordinal == len(indices) - 1:
                print(
                    json.dumps(
                        {"captures_audited": ordinal + 1, "failures": len(failures)}
                    ),
                    flush=True,
                )

    report = {
        "schema": "oneshotscan-physical-bending-training-audit-v1",
        "scope": "training-only geometry and rendering support; no native accuracy",
        "qualifies_scanner_accuracy": False,
        "manifest_sha256": file_hash(manifest),
        "seed": seed,
        "analysis_edge": edge,
        "training_captures": len(indices),
        "counts": dict(counts),
        "failures": failures,
        "render_wall_seconds": {
            "median": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
        },
        "wall_seconds": time.perf_counter() - started,
        "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }

    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT", output / "report.json", flush=True)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--edge", type=int, default=640)
    parser.add_argument("--seed", type=int, default=10931)
    parser.add_argument("--limit", type=int)

    report = audit(**vars(parser.parse_args()))

    if report["failures"]:
        raise SystemExit("Inspect failed synthetic views before training")


if __name__ == "__main__":
    main()
