"""Check archived hashes, pooled statistics and method-independent proxy matches.

This reads saved numerical evidence only. It performs no inference, matching,
threshold selection or network access. Run after export_raw_v2_evidence.py.
Exact RGB/map replays are a separate check performed by that exporter.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


GROUPS = ("models", "extended", "agreement", "production")


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest(path):
    manifest = load(path)
    entries = manifest["files"] if isinstance(manifest, dict) else manifest
    for entry in entries:
        file = Path(entry["path"])
        require(file.stat().st_size == entry["bytes"], f"Size changed: {file}")
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == entry["sha256"], f"Hash changed: {file}")
    return {"files": len(entries), "bytes": sum(x["bytes"] for x in entries)}


def check_dense(data):
    results = {}
    names = [f"raw-{group}-uvdoc-v2" for group in GROUPS]
    names += ["raw-boundary-flip4-v2"]
    for name in names:
        directory = data / name
        report = load(directory / "report.json")
        require(len(report["per_sample"]) == 50, f"Incomplete run: {name}")
        summary = {}
        for method, expected in report["summary_source_px"].items():
            pieces = []
            for row in report["per_sample"]:
                with np.load(
                    directory / row["id"] / "errors.npz", allow_pickle=False
                ) as saved:
                    error = saved[method].reshape(-1)
                    require(
                        error.size == 45 * 31 and np.isfinite(error).all(),
                        f"Bad errors: {name}/{row['id']}/{method}",
                    )
                    pieces.append(error.copy())
            pooled = np.concatenate(pieces)
            actual = {
                "median": float(np.median(pooled)),
                "p95": float(np.quantile(pooled, 0.95)),
            }
            for key in actual:
                require(
                    np.isclose(actual[key], expected[key], rtol=0, atol=1e-10),
                    f"Wrong aggregate: {name}/{method}/{key}",
                )
            summary[method] = actual
        results[name] = summary
    return results


def check_sparse(data):
    results, common = {}, {}
    for split in ("development", "confirmation"):
        for group in (*GROUPS, "boundary"):
            name = f"warpdoc-{group}-{split}-final-v2"
            directory = data / name
            report = load(directory / "report.json")
            rows = report["per_sample"]
            require(len(rows) == 6, f"Incomplete split: {name}")
            require(
                sum(x["common_mutual_matches"] >= 12 for x in rows) == 3,
                f"Coverage changed: {name}",
            )
            for method, expected in report["summary"].items():
                pieces, medians = [], []
                for row in rows:
                    key = (split, row["id"])
                    with np.load(
                        directory / (row["id"] + ".npz"), allow_pickle=False
                    ) as saved:
                        matches = tuple(
                            saved[k].copy()
                            for k in (
                                "source_xy",
                                "reference_xy",
                                "evaluation_indices",
                                "calibration_indices",
                            )
                        )
                        if key in common:
                            require(
                                all(
                                    np.array_equal(a, b)
                                    for a, b in zip(common[key], matches)
                                ),
                                f"Method-dependent matches/split: {key}",
                            )
                        else:
                            common[key] = matches
                        error = saved[method + "_errors_diagonal"].copy()
                        require(
                            len(error) == len(saved["evaluation_indices"]),
                            f"Evaluation points dropped: {key}/{method}",
                        )
                        unsupported = ~saved[method + "_supported"][
                            saved["evaluation_indices"]
                        ]
                        require(
                            (error[unsupported] == 1).all(),
                            f"Unsupported errors not penalized: {key}/{method}",
                        )
                        pieces.extend(error.tolist())
                        if len(error):
                            medians.append(float(np.median(error)))
                actual = {
                    "median_diagonal": float(np.median(pieces)),
                    "p95_diagonal": float(np.quantile(pieces, 0.95)),
                    "macro_mean_capture_median_nonempty": float(np.mean(medians)),
                }
                for field in actual:
                    require(
                        np.isclose(actual[field], expected[field], rtol=0, atol=1e-12),
                        f"Wrong sparse aggregate: {name}/{method}/{field}",
                    )
                results[f"{name}/{method}"] = actual
    return results


def main(args):
    result = {
        "v1_immutable_manifest": check_manifest(
            Path("docs/data/raw-scanner-v1/manifest.json")
        ),
        "v2_manifest": check_manifest(args.data / "manifest.json"),
        "dense_recomputed": check_dense(args.data),
        "sparse_recomputed_common_matches_exact": check_sparse(args.data),
    }
    replays = load(args.data / "replay.json")
    require(
        len(replays) == load(args.data / "index.json")["replay_count"],
        "Wrong replay count",
    )
    for record in replays:
        require(
            all(
                record[k]
                for k in (
                    "source_digest_exact",
                    "png_replay_exact",
                    "photo_bounds_mask_replay_exact",
                )
            ),
            "Failed replay",
        )
    links = 0
    for file in (
        Path("README.md"),
        Path("docs/raw-scanner.md"),
        Path("docs/raw-scanner-v2.md"),
        args.gallery,
    ):
        for target in re.findall(r"\]\(([^)]+)\)", file.read_text()):
            if "://" in target or target.startswith("#"):
                continue
            require(
                (file.parent / target.split("#", 1)[0]).exists(),
                f"Broken link: {file}: {target}",
            )
            links += 1
    result.update(replay_count=len(replays), local_links_checked=links)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"Verified {result['v2_manifest']['files']} v2 hashes, immutable v1, all dense/proxy aggregates, common matches, {len(replays)} recorded exact replays, {links} local links"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("docs/data/raw-scanner-v2"))
    parser.add_argument(
        "--gallery", type=Path, default=Path("docs/examples/raw-scanner-v2/gallery.md")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/raw-v2-final-audit.json")
    )
    main(parser.parse_args())
