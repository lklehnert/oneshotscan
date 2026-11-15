"""Freeze all learned-control regression maps, then score in a separate action.

No reference-driven inference, checkpoint choice or material-chart matching.
Historical C4 tables are deliberately not used as this comparison's metric.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.io import load_mat_array, read_rgb, write_json
from oneshotscan.geometry.docres import PaperMaskPredictor
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.geometry.framed_grid import FramedGridPredictor
from oneshotscan.pipeline.raw_scan import (
    check_grid,
    output_size,
    render_raw,
    sample_grid,
    save_raw_scan,
    source_digest,
)
from research.raw_v3_learning.predictor import FineTunedGridPredictor, sha256


DATASETS = ("uvdoc", "native", "warpdoc")
BASE = Path("docs/data/raw-scanner-v2")


def distribution(values):
    values = np.asarray(values)
    return {
        "count": int(values.size),
        "median": float(np.median(values)) if values.size else None,
        "p95": float(np.quantile(values, 0.95)) if values.size else None,
        "maximum": float(np.max(values)) if values.size else None,
    }


def store_map(directory, photo, grid, alignment, render):
    """Validate geometry, keep even rejected predictions, sample original once."""
    failure = None
    try:
        check_grid(grid)
    except ValueError as exc:
        failure = str(exc)
    hw = output_size(grid, long_edge=1200) if failure is None else (0, 0)
    if failure is None and render:
        image, valid = render_raw(photo, grid, hw, alignment=alignment)
        diagnostics = {
            "source_sha256": source_digest(photo),
            "source_hw": list(photo.shape[:2]),
            "output_hw": list(hw),
            "grid_alignment": alignment,
            "generated_texture": False,
            "illumination_correction": False,
            "photo_bounds_valid_fraction": float(valid.mean()),
        }
        save_raw_scan(
            directory,
            {
                "xy": grid,
                "image": image,
                "valid": valid,
                "diagnostics": diagnostics,
            },
        )
    else:
        directory.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(
            directory / "backward-map.npz",
            xy=grid,
            output_hw=np.asarray(hw),
            grid_alignment=alignment,
        )
    return failure


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Validated CUDA inference required; no CPU fallback")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    foreground = PaperMaskPredictor("artifacts/models/mbd.pkl", device="cuda")
    predictors, receipts = {}, {}
    for mode in ("head", "full"):
        model = FineTunedGridPredictor(args.training / f"{mode}-v1")
        receipts[mode] = model.receipt
        predictors[f"{mode}-fast"] = model
        predictors[f"{mode}-balanced"] = FramedGridPredictor(model, safe_fallback=True)
        predictors[f"{mode}-framed"] = FramedGridPredictor(
            model,
            foreground=foreground,
            safe_fallback=True,
        )
    records = []
    for dataset in DATASETS:
        baseline = BASE / f"raw-production-{dataset}-v2"
        source_report = json.loads((baseline / "report.json").read_text())
        for source in source_report["per_sample"]:
            photo_path, identifier = Path(source["image"]), source["id"]
            if sha256(photo_path) != source["file_sha256"]:
                raise ValueError("Previously frozen source image changed")
            photo = read_rgb(photo_path)
            row = {
                key: source[key] for key in ("id", "image", "file_sha256", "source_hw")
            }
            row.update(dataset=dataset, methods={})
            render = dataset != "uvdoc" or identifier in {
                "00000",
                "00001",
                "00002",
                "00003",
            }
            for name in ("balanced", "framed", *predictors):
                directory = args.output / dataset / identifier / name
                failure, alignment = None, "endpoints"
                start = time.perf_counter()
                if name in {"balanced", "framed"}:
                    method = source["methods"][name]
                    failure = method["failure"]
                    if failure is None:
                        with np.load(
                            baseline / identifier / name / "backward-map.npz",
                            allow_pickle=False,
                        ) as saved:
                            grid, alignment = saved["xy"].copy(), str(
                                saved["grid_alignment"]
                            )
                else:
                    try:
                        prediction = predictors[name].predict_frame(photo)
                        grid = prediction["xy"]
                        alignment = prediction.get("grid_alignment", "endpoints")
                        torch.cuda.synchronize()
                    except ValueError as exc:
                        failure = str(exc)
                if failure is None:
                    failure = store_map(directory, photo, grid, alignment, render)
                row["methods"][name] = {
                    "failure": failure,
                    "seconds": time.perf_counter() - start,
                    "map_file": (
                        str((directory / "backward-map.npz").relative_to(args.output))
                        if (directory / "backward-map.npz").exists()
                        else None
                    ),
                }
            records.append(row)
            print(
                dataset,
                identifier,
                {n: m["failure"] for n, m in row["methods"].items()},
                flush=True,
            )
    protocol = args.output / "protocol.md"
    protocol.write_bytes(Path("docs/raw-scanner-v3-protocol.md").read_bytes())
    files = {
        str(path.relative_to(args.output)): sha256(path)
        for path in sorted(args.output.rglob("*"))
        if path.is_file()
    }
    write_json(
        args.output / "freeze.json",
        {
            "complete": True,
            "references_opened": False,
            "chart": "fixed native chart; no label-dependent rotation/reflection",
            "checkpoints": receipts,
            "per_sample": records,
            "files_sha256": files,
            "inference_source_sha256": sha256(__file__),
            "predictor_source_sha256": sha256("research/raw_v3_learning/predictor.py"),
        },
    )


def verify_freeze(output):
    receipt = json.loads((output / "freeze.json").read_text())
    if not receipt["complete"] or receipt["references_opened"]:
        raise ValueError("Incomplete or non-blind inference receipt")
    if len(receipt["per_sample"]) != 65:
        raise ValueError("All 50+3+12 predeclared captures are required")
    identities = {(row["dataset"], row["id"]) for row in receipt["per_sample"]}
    if len(identities) != 65 or any(
        sum(dataset == key for dataset, _ in identities) != count
        for key, count in (("uvdoc", 50), ("native", 3), ("warpdoc", 12))
    ):
        raise ValueError("Duplicated or missing regression captures")
    for checkpoint in receipt["checkpoints"].values():
        if sha256(checkpoint["checkpoint"]) != checkpoint["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint changed after inference")
    for filename, digest in receipt["files_sha256"].items():
        if sha256(output / filename) != digest:
            raise ValueError(f"Frozen inference artifact changed: {filename}")
    for row in receipt["per_sample"]:
        if sha256(row["image"]) != row["file_sha256"]:
            raise ValueError("Frozen source photograph changed")
    return receipt


def load_map(output, method):
    with np.load(output / method["map_file"], allow_pickle=False) as saved:
        return saved["xy"].copy(), str(saved["grid_alignment"])


def dense_errors(grid, alignment, target, source_hw, failure=None):
    """One declared chart, no gauge search, with explicit rejection penalties."""
    penalty = float(np.hypot(*source_hw))
    if failure is not None:
        return np.full(target.shape[:2], penalty)
    check_grid(grid)
    xy = sample_grid(grid, uv_lattice(target.shape[:2]), alignment=alignment)
    error = np.linalg.norm(xy - target, axis=-1)
    height, width = source_hw
    outside = (xy < 0).any(-1) | (xy > [width - 1, height - 1]).any(-1)
    error[outside] = penalty
    return error


def reference_grid(row, compositions):
    if row["dataset"] == "uvdoc":
        root = Path("data/raw-scan-benchmark")
        metadata = json.loads(
            (root / "metadata_sample" / (row["id"] + ".json")).read_text()
        )
        return load_mat_array(
            root / "grid2d" / (metadata["geom_name"] + ".mat"), "grid2d"
        )[::2, ::2]
    composition = next(
        x["composition"] for x in compositions["per_sample"] if x["id"] == row["id"]
    )
    grid = load_mat_array(
        Path("data/raw-native-references") / (row["id"] + ".mat"), "grid2d"
    )
    height, width = composition["source_rgb_hw"]
    for _ in range(composition["quarter_turns_ccw"]):
        # Recorded source-photo transform only, NOT material-chart selection.
        grid = np.stack([grid[..., 1], width - 1 - grid[..., 0]], -1)
        height, width = width, height
    transform = np.asarray(composition["affine"])
    return grid @ transform[:, :2].T + transform[:, 2]


def score_warpdoc(row, output):
    from oneshotscan.evaluation.paired_geometry import (
        affine_gauge_errors,
        common_correspondences,
        invert_grid,
    )

    category, identifier = row["id"].rsplit("-", 1)
    reference = read_rgb(
        Path("data/warpdoc-check-v2/digital") / category / (identifier + ".jpg")
    )
    source_xy, target_xy = common_correspondences(read_rgb(row["image"]), reference)
    arrays = {"source_xy": source_xy, "reference_xy": target_xy}
    coordinates, supported, scores = {}, {}, {}
    for name, method in row["methods"].items():
        uv, valid = np.zeros_like(source_xy), np.zeros(len(source_xy), bool)
        if method["failure"] is None and len(source_xy):
            grid, alignment = load_map(output, method)
            uv, valid = invert_grid(grid, source_xy, alignment=alignment)
        error, evaluation, calibration = affine_gauge_errors(
            uv, valid, target_xy, reference.shape[:2]
        )
        arrays[name + "_errors_diagonal"] = error
        arrays[name + "_uv"], arrays[name + "_supported"] = uv, valid
        coordinates[name], supported[name] = uv, valid
        scores[name] = {
            **distribution(error),
            "match_support": float(valid.mean()) if len(valid) else 0,
            "failure": method["failure"],
        }
    arrays["evaluation_indices"], arrays["calibration_indices"] = (
        evaluation,
        calibration,
    )
    if row["id"] == "fold-0001":
        # Fixed framed-baseline spatial membership; identical indices for all arms.
        uv, valid = coordinates["framed"], supported["framed"]
        tiles = np.full(len(uv), -1)
        cells = np.minimum((uv[valid] * 3).astype(int), 2)
        tiles[valid] = cells[:, 1] * 3 + cells[:, 0]
        arrays["framed_baseline_tiles"] = tiles
        for name in scores:
            scores[name]["fixed_spatial_tiles"] = {
                str(tile): distribution(
                    arrays[name + "_errors_diagonal"][tiles[evaluation] == tile]
                )
                for tile in range(9)
            }
    return {
        "common_mutual_matches": len(source_xy),
        "insufficient_matches": len(source_xy) < 12,
        "methods": scores,
    }, arrays


def score(args):
    receipt = verify_freeze(args.output)
    destination = args.output / "scores"
    destination.mkdir(exist_ok=False)
    compositions = json.loads(
        Path("docs/data/content-and-cyclic-v1/cyclic-native-report.json").read_text()
    )
    records, pooled = [], {}
    for row in receipt["per_sample"]:
        if row["dataset"] == "warpdoc":
            result, arrays = score_warpdoc(row, args.output)
        else:
            target = reference_grid(row, compositions)
            arrays, methods = {"reference": target}, {}
            for name, method in row["methods"].items():
                grid, alignment = (
                    load_map(args.output, method)
                    if method["failure"] is None
                    else (None, None)
                )
                error = dense_errors(
                    grid, alignment, target, row["source_hw"], method["failure"]
                )
                arrays[name] = error
                methods[name] = {**distribution(error), "failure": method["failure"]}
                pooled.setdefault(row["dataset"], {}).setdefault(name, []).extend(
                    error.ravel().tolist()
                )
            result = {"methods": methods}
        np.savez_compressed(destination / f"{row['dataset']}-{row['id']}.npz", **arrays)
        records.append({"id": row["id"], "dataset": row["dataset"], **result})
    write_json(
        destination / "report.json",
        {
            "scope": "Consumed regression/development only; not independent generalization",
            "dense_metric": "Fixed native chart, UVDoc45x31/native89x61 source pixels; rejected/outside nodes get source-diagonal penalties; NO C4 search",
            "warpdoc_metric": "Common SIFT + fixed calibration-affine proxy; sparse, not dense truth; zero matches contribute no errors",
            "freeze_sha256": sha256(args.output / "freeze.json"),
            "scorer_sha256": sha256(__file__),
            "pooled_dense": {
                d: {n: distribution(v) for n, v in m.items()} for d, m in pooled.items()
            },
            "per_sample": records,
        },
    )
    print(
        json.dumps(
            {d: {n: distribution(v) for n, v in m.items()} for d, m in pooled.items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/raw-v3-learning/regression-v1")
    )
    parser.add_argument(
        "--training", type=Path, default=Path("artifacts/raw-v3-learning")
    )
    args = parser.parse_args()
    (freeze if args.action == "freeze" else score)(args)
