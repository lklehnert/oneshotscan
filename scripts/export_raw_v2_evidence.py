"""Package completed v2 runs and a failure-inclusive gallery; no inference.

All numerical maps/errors/reports are retained, but only gallery PNGs are
duplicated. Original dataset photos and model weights remain separate assets.
Destinations must be fresh. Every displayed successful scan is replay-verified.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb, write_json
from verify_raw_replay import verify


NATIVE_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
BENCHMARK_IDS = ("00001", "00016", "00023", "00041")
GROUPS = ("models", "extended", "agreement", "production")
DATASETS = ("uvdoc", "warpdoc", "native")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_evidence(source, destination):
    """Resume interrupted copies only when their complete bytes already match."""
    if destination.is_file() and digest(source) == digest(destination):
        return
    shutil.copyfile(source, destination)


def copy_numerical_run(source, destination):
    if not (source / "report.json").is_file():
        raise FileNotFoundError(f"Incomplete required run: {source}")
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".npz"}:
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy_evidence(path, target)
    print(f"Copied numerical run: {source.name}", flush=True)


def gallery_case(dataset, identifier, variants, examples, data, replay_records):
    print(f"Replay gallery case: {dataset}/{identifier}", flush=True)
    if dataset == "native":
        source = Path(f"docs/examples/content-cyclic-native-v1/{identifier}-input.png")
    elif dataset == "uvdoc":
        source = Path(f"data/raw-scan-benchmark/img/{identifier}.png")
    else:
        category, number = identifier.rsplit("-", 1)
        source = Path(f"data/warpdoc-check-v2/image/{category}/{number}.jpg")
    photo = read_rgb(source)
    preview = examples / f"{dataset}-{identifier}-input.png"
    image = Image.fromarray(np.rint(photo * 255).astype(np.uint8))
    image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    image.save(preview)
    lines = [
        f"### {dataset}: {identifier}\n",
        f"![Original input preview]({preview.name})\n",
    ]
    columns, cells = [], []
    for run_name, method, label in variants:
        report = json.loads((data / run_name / "report.json").read_text())
        row = next(x for x in report["per_sample"] if x["id"] == identifier)
        record = row["methods"][method]
        columns.append(label)
        if record["failure"] is not None:
            cells.append("**Rejected**: " + record["failure"])
            continue
        relative = Path(identifier) / method
        original = Path("artifacts") / run_name / relative
        saved = data / run_name / relative
        for filename in ("scan.png", "valid.png"):
            copy_evidence(original / filename, saved / filename)
        replay_records.append(verify(source, saved, photo=photo))
        link = os.path.relpath(saved / "scan.png", examples)
        cells.append(f"![{label}]({link})")
    lines.extend(
        [
            "| " + " | ".join(columns) + " |",
            "|" + "---|" * len(columns),
            "| " + " | ".join(cells) + " |\n",
        ]
    )
    return lines


def main(args):
    data, examples = args.data_output, args.examples_output
    if args.resume_incomplete:
        if (
            not data.is_dir()
            or not examples.is_dir()
            or (data / "manifest.json").exists()
        ):
            raise ValueError(
                "Resume needs both incomplete directories and no final manifest"
            )
    elif data.exists() or examples.exists():
        raise FileExistsError("Evidence destinations must both be fresh")
    data.mkdir(parents=True, exist_ok=args.resume_incomplete)
    examples.mkdir(parents=True, exist_ok=args.resume_incomplete)
    runs = [f"raw-{group}-{dataset}-v2" for group in GROUPS for dataset in DATASETS]
    runs += [
        "uvdoc-refinements-v2",
        "raw-native-scores-v2",
        "raw-extended-native-scores-v2",
        "raw-agreement-native-scores-v2",
        "raw-production-native-scores-v2",
        "raw-boundary-flip4-v2",
        "raw-boundary-native-v2",
        "raw-boundary-native-scores-v2",
        "raw-boundary-warpdoc-v2",
    ]
    runs += [
        f"warpdoc-{group}-{split}-final-v2"
        for group in (*GROUPS, "boundary")
        for split in ("development", "confirmation")
    ]
    for name in runs:
        copy_numerical_run(Path("artifacts") / name, data / name)
    copy_numerical_run(
        Path("artifacts/boundary-refinement-v2/probe"), data / "boundary-on-v1"
    )
    for source, name in (
        ("data/raw-scan-benchmark/receipt.json", "uvdoc-receipt.json"),
        ("data/warpdoc-check-v2/receipt.json", "warpdoc-receipt.json"),
        ("data/raw-native-references/receipt.json", "native-receipt.json"),
        ("artifacts/raw-v2-regressions-final.log", "tests.log"),
    ):
        copy_evidence(Path(source), data / name)
    lines = [
        "# Raw scanner v2: inputs, outputs and failures\n",
        "[Method, complete results and limitations](../../raw-scanner-v2.md). "
        "Input previews are at most1000px; scores/maps refer to the full originals. "
        "Scan PNGs are copied unchanged from1200-long-edge original-RGB renders. "
        "No reference-dependent orientation is applied. Jacobians and exact replay "
        "do NOT prove correct page localization or geometry. Third-party benchmark "
        "content retains its original rights; no new dataset license is granted.\n",
        "## Three previously consumed development compositions\n",
        "Not new phone photos or an independent holdout. All three old cases, "
        "including regressions from optional boundary refinement, are shown.\n",
    ]
    replay_records = []
    native_variants = [
        ("raw-models-native-v2", "v1", "v1 full frame"),
        ("raw-production-native-v2", "framed", "v2 learned framing +4 views"),
        ("raw-boundary-native-v2", "boundary", "Framed + optional boundary"),
        ("raw-models-native-v2", "docres", "DocRes (alternative)"),
        (
            "raw-extended-native-v2",
            "docscanner_coarse",
            "DocScanner fixed lattice (NC research)",
        ),
    ]
    for identifier in NATIVE_IDS:
        lines += gallery_case(
            "native", identifier, native_variants, examples, data, replay_records
        )
    lines += [
        "## Four fixed UVDoc indices\n",
        "Same indices as v1, not cherry-picked new successes. Composite appearance "
        "on measured geometry; previously consumed development data. Full50 errors "
        "and all rejections of all tested methods remain in the numerical archive.\n",
    ]
    benchmark_variants = [
        ("raw-models-uvdoc-v2", "v1", "v1"),
        ("raw-production-uvdoc-v2", "balanced", "v2 balanced (default)"),
        ("raw-boundary-flip4-v2", "boundary", "Balanced + optional boundary"),
        ("raw-production-uvdoc-v2", "framed", "Framed (can regress)"),
    ]
    for identifier in BENCHMARK_IDS:
        lines += gallery_case(
            "uvdoc", identifier, benchmark_variants, examples, data, replay_records
        )
    lines += [
        "## All12 predeclared WarpDoc camera photos\n",
        "Six categories, indices0000/0001; not twelve independent source documents. "
        "The sparse correspondence scores are noisy proxies with insufficient "
        "matches on several captures, not dense ground truth or a universal ranking. "
        "Rejected cases are deliberately retained below.\n",
    ]
    warp_variants = [
        ("raw-models-warpdoc-v2", "v1", "v1"),
        ("raw-production-warpdoc-v2", "balanced", "Balanced"),
        ("raw-production-warpdoc-v2", "framed", "Framed"),
        ("raw-boundary-warpdoc-v2", "boundary", "Framed + optional boundary"),
        ("raw-models-warpdoc-v2", "docres", "DocRes (alternative)"),
    ]
    for category in ("curved", "fold", "incomplete", "perspective", "random", "rotate"):
        for number in ("0000", "0001"):
            lines += gallery_case(
                "warpdoc",
                f"{category}-{number}",
                warp_variants,
                examples,
                data,
                replay_records,
            )
    gallery_replays = len(replay_records)
    comparisons = []
    for quality, source, frozen_run, identifier, method in (
        (
            "balanced",
            "data/raw-scan-benchmark/img/00001.png",
            "raw-production-uvdoc-v2",
            "00001",
            "balanced",
        ),
        (
            "boundary",
            "data/raw-scan-benchmark/img/00001.png",
            "raw-boundary-flip4-v2",
            "00001",
            "boundary",
        ),
        (
            "framed",
            "docs/examples/content-cyclic-native-v1/08_00018_1-input.png",
            "raw-production-native-v2",
            "08_00018_1",
            "framed",
        ),
    ):
        maps = []
        for device in ("cpu", "cuda"):
            name = f"raw-v2-cli-{quality}-{device}"
            original, saved = Path("artifacts") / name, data / name
            saved.mkdir(exist_ok=args.resume_incomplete)
            for filename in (
                "scan.png",
                "valid.png",
                "backward-map.npz",
                "diagnostics.json",
            ):
                copy_evidence(original / filename, saved / filename)
            replay_records.append(verify(source, saved))
            with np.load(saved / "backward-map.npz", allow_pickle=False) as grid:
                maps.append(grid["xy"].copy())
        with np.load(
            data / frozen_run / identifier / method / "backward-map.npz",
            allow_pickle=False,
        ) as frozen:
            frozen_exact = np.array_equal(maps[1], frozen["xy"])
        if not frozen_exact:
            raise ValueError(
                f"Current CUDA CLI geometry differs from frozen comparison: {quality}"
            )
        delta = np.linalg.norm(maps[0] - maps[1], axis=-1)
        comparisons.append(
            {
                "quality": quality,
                "source": source,
                "cpu_cuda_max_source_px": float(delta.max()),
                "cpu_cuda_median_source_px": float(np.median(delta)),
                "cuda_geometry_equals_frozen_comparison_exactly": frozen_exact,
            }
        )
    (examples / "gallery.md").write_text("\n".join(lines) + "\n")
    write_json(data / "cpu-cuda-comparison.json", comparisons)
    write_json(data / "replay.json", replay_records)
    write_json(
        data / "index.json",
        {
            "runs": runs,
            "replay_count": len(replay_records),
            "gallery_successful_replays": gallery_replays,
            "cli_smoke_replays": len(replay_records) - gallery_replays,
            "no_inference_during_export": True,
        },
    )
    manifest = []
    for root in (data, examples):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                manifest.append(
                    {
                        "path": str(path),
                        "bytes": path.stat().st_size,
                        "sha256": digest(path),
                    }
                )
    write_json(data / "manifest.json", manifest)
    print(
        f"Packaged {len(manifest)} files; {len(replay_records)} exact PNG/mask replays"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-output", type=Path, default=Path("docs/data/raw-scanner-v2")
    )
    parser.add_argument(
        "--examples-output", type=Path, default=Path("docs/examples/raw-scanner-v2")
    )
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="Resume this export after interruption; refuses an existing final manifest",
    )
    main(parser.parse_args())
