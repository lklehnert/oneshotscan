"""Freeze interior proposals, then replay the public v4 geometric scores."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.evaluation.paired_geometry import affine_gauge_errors, invert_grid
from oneshotscan.pipeline.raw_scan import render_raw, source_digest
from research.raw_v4_followup.interior import ARMS, transfer
from scripts.compare_raw_v3_learning import dense_errors

ARCHIVE = Path("docs/data/raw-scanner-v4/localization")
PROTOCOL = Path("docs/raw-v4-followup-protocol.md")
WARP_CASES = ("fold-0001", "random-0000", "random-0001", "rotate-0000", "rotate-0001")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_rows():
    records = sorted(ARCHIVE.glob("*/*/prediction-record.json"))
    rows = [json.loads(path.read_text()) for path in records]
    counts = {
        key: sum(r["dataset"] == key for r in rows)
        for key in ("uvdoc", "native", "warpdoc")
    }
    if counts != {"uvdoc": 50, "native": 3, "warpdoc": 12} or len(rows) != 65:
        raise ValueError(f"Expected the complete exported v4 set, got {counts}")

    return rows


def read_map(row, arm):
    method = row["methods"][arm]
    if method["failure"] is not None:
        return None, None

    path = ARCHIVE / method["map_file"]
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["grid_alignment"]) != "endpoints":
            raise ValueError(f"Unexpected alignment in {path}")

        return saved["xy"], tuple(saved["output_hw"])


def warp_photo(data, row):
    category, number = row["id"].rsplit("-", 1)
    path = data / "image" / category / f"{number}.jpg"
    if digest(path) != row["file_sha256"]:
        raise ValueError(f"Expected archived WarpDoc photograph: {path}")

    return read_rgb(path)


def freeze(output):
    rows = archive_rows()
    output.mkdir(parents=True, exist_ok=False)
    recorded = []
    for row in rows:
        relative = Path(row["dataset"]) / row["id"]
        anchor, shape = read_map(row, "localized")
        donor, _ = read_map(row, "balanced")
        fields = {"localized": anchor}
        methods = {}
        for name, projective in ARMS.items():
            candidate, diagnostics = transfer(
                anchor, donor, row["source_hw"], projective=projective
            )
            fields[name] = candidate
            methods[name] = diagnostics

        path = output / relative.with_suffix(".npz")
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, output_hw=shape, **fields)
        archived = {
            arm: digest(ARCHIVE / row["methods"][arm]["map_file"])
            for arm in ("localized", "balanced")
            if row["methods"][arm]["map_file"] is not None
        }
        recorded.append(
            {
                "id": row["id"],
                "dataset": row["dataset"],
                "source_hw": row["source_hw"],
                "source_file_sha256": row["file_sha256"],
                "archived_map_sha256": archived,
                "map": str(path.relative_to(output)),
                "sha256": digest(path),
                "methods": methods,
            }
        )

    sources = [Path(__file__), Path("research/raw_v4_followup/interior.py"), PROTOCOL]
    write_json(
        output / "freeze.json",
        {
            "schema": "raw-v4-archived-interior-transfer-v1",
            "complete": True,
            "references_opened": False,
            "sources_sha256": {str(p): digest(p) for p in sources},
            "rows": recorded,
        },
    )
    print(f"Froze {len(recorded)} cases in {output}")


def frozen_cases(output):
    manifest = json.loads((output / "freeze.json").read_text())
    if (
        not manifest["complete"]
        or manifest["references_opened"]
        or len(manifest["rows"]) != 65
    ):
        raise ValueError("Incomplete source-only freeze")

    if any(digest(Path(p)) != sha for p, sha in manifest["sources_sha256"].items()):
        raise ValueError("Experiment source changed after freeze")

    for row in manifest["rows"]:
        path = output / row["map"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Frozen map changed: {path}")

        with np.load(path, allow_pickle=False) as bundle:
            yield row, bundle


def distribution(errors):
    return {
        "count": int(errors.size),
        "median": float(np.median(errors)) if errors.size else None,
        "p95": float(np.quantile(errors, 0.95)) if errors.size else None,
    }


def score(output, data):
    summary_path = output / "scores.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)

    names = ("localized", *ARMS)
    pooled = {
        dataset: {arm: [] for arm in names}
        for dataset in ("uvdoc", "native", "warpdoc")
    }
    per_case = []
    for row, bundle in frozen_cases(output):
        sample, dataset = row["id"], row["dataset"]
        reference_path = ARCHIVE / "scores" / f"{dataset}-{sample}.npz"
        with np.load(reference_path, allow_pickle=False) as reference:
            results = {}
            if dataset == "warpdoc":
                category, number = sample.rsplit("-", 1)
                target_hw = read_rgb(
                    data / "digital" / category / f"{number}.jpg"
                ).shape[:2]
                points = reference["source_xy"]
                for arm in names:
                    uv, valid = invert_grid(bundle[arm], points)
                    errors, evaluation, calibration = affine_gauge_errors(
                        uv, valid, reference["reference_xy"], target_hw
                    )
                    np.testing.assert_array_equal(
                        evaluation, reference["evaluation_indices"]
                    )
                    np.testing.assert_array_equal(
                        calibration, reference["calibration_indices"]
                    )
                    if arm == "localized":
                        np.testing.assert_allclose(
                            errors,
                            reference["localized_errors_diagonal"],
                            atol=1e-10,
                            rtol=0,
                        )
                        np.testing.assert_array_equal(
                            valid, reference["localized_supported"]
                        )

                    results[arm] = {
                        **distribution(errors),
                        "support": float(valid.mean()) if len(valid) else None,
                    }
                    pooled[dataset][arm].append(errors.ravel())

            else:
                for arm in names:
                    errors = dense_errors(
                        bundle[arm],
                        "endpoints",
                        reference["reference"],
                        row["source_hw"],
                    )
                    if arm == "localized":
                        np.testing.assert_allclose(
                            errors, reference["localized"], atol=1e-8, rtol=0
                        )

                    results[arm] = distribution(errors)
                    pooled[dataset][arm].append(errors.ravel())

        per_case.append(
            {
                "dataset": dataset,
                "id": sample,
                "arms": results,
                "reference_sha256": digest(reference_path),
            }
        )

    write_json(
        summary_path,
        {
            "freeze_sha256": digest(output / "freeze.json"),
            "localized_score_replay_verified": True,
            "dense_unit": "source photograph pixels",
            "warpdoc_unit": "fraction of reference diagonal (sparse proxy)",
            "pooled": {
                dataset: {
                    arm: distribution(np.concatenate(v)) for arm, v in arms.items()
                }
                for dataset, arms in pooled.items()
            },
            "per_case": per_case,
        },
    )
    print(f"Replayed and scored {len(per_case)} cases")


def render(output, data):
    destination = output / "comparison"
    destination.mkdir(exist_ok=False)
    rows = {row["id"]: row for row in archive_rows() if row["dataset"] == "warpdoc"}
    for record, bundle in frozen_cases(output):
        case = record["id"]
        if record["dataset"] != "warpdoc" or case not in WARP_CASES:
            continue

        row = rows[case]
        photo = warp_photo(data, row)
        provenance = json.loads(
            (ARCHIVE / "warpdoc" / case / "localized" / "diagnostics.json").read_text()
        )
        if source_digest(photo) != provenance["source_sha256"]:
            raise ValueError(
                f"Decoded source disagrees with archived replay for {case}"
            )

        shape = tuple(bundle["output_hw"])
        for arm in ("localized", *ARMS):
            raw, _ = render_raw(photo, bundle[arm], shape)
            write_rgb(destination / f"{case}-{arm}.png", raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "render"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/warpdoc-check-v2"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.action == "freeze":
        freeze(args.output)
    elif args.action == "score":
        score(args.output, args.data)
    else:
        render(args.output, args.data)


if __name__ == "__main__":
    main()
