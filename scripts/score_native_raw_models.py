"""Score frozen model maps on the three previously consumed native compositions.

The original MATLAB coordinates must undergo the recorded gallery composition.
No inference or reference-dependent output selection takes place here.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import load_mat_array, write_json
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    inference = json.loads((args.predictions / "report.json").read_text())
    compositions = json.loads(
        Path("docs/data/content-and-cyclic-v1/cyclic-native-report.json").read_text()
    )
    records = []
    for row in inference["per_sample"]:
        identifier = row["id"]
        composition = next(
            x["composition"]
            for x in compositions["per_sample"]
            if x["id"] == identifier
        )
        reference = load_mat_array(args.references / (identifier + ".mat"), "grid2d")
        height, width = composition["source_rgb_hw"]
        for _ in range(composition["quarter_turns_ccw"]):
            reference = np.stack([reference[..., 1], width - 1 - reference[..., 0]], -1)
            height, width = width, height
        transform = np.asarray(composition["affine"])
        reference = reference @ transform[:, :2].T + transform[:, 2]
        uv = uv_lattice(reference.shape[:2])
        arrays, scores = {"reference": reference}, {}
        for name, method in row["methods"].items():
            turn = None
            if method["failure"] is not None:
                error = np.full(reference.shape[:2], np.hypot(*row["source_hw"]))
            else:
                with np.load(
                    args.predictions / identifier / name / "backward-map.npz",
                    allow_pickle=False,
                ) as saved:
                    grid, alignment = saved["xy"], str(saved["grid_alignment"])
                candidates = [
                    sample_grid(np.rot90(grid, k), uv, alignment=alignment)
                    for k in range(4)
                ]
                distances = [np.linalg.norm(x - reference, axis=-1) for x in candidates]
                turn = int(np.argmin([np.median(x) for x in distances]))
                xy, error = candidates[turn], distances[turn]
                h, w = row["source_hw"]
                outside = (xy[..., 0] < 0) | (xy[..., 0] > w - 1)
                outside |= (xy[..., 1] < 0) | (xy[..., 1] > h - 1)
                error[outside] = np.hypot(h, w)
            arrays[name] = error
            scores[name] = {
                "median": float(np.median(error)),
                "p95": float(np.quantile(error, 0.95)),
                "metric_only_chart_turns": turn,
                "failure": method["failure"],
            }
        np.savez_compressed(args.output / (identifier + ".npz"), **arrays)
        records.append({"id": identifier, "scores_source_px": scores})
        print(identifier, scores, flush=True)
    write_json(
        args.output / "report.json",
        {
            "scope": "Three previously consumed development compositions; NOT a fresh holdout",
            "metric": "Same 89x61 composed-source nodes, best C4 scoring gauge; rejected/outside nodes get source-diagonal penalties",
            "predictions": str(args.predictions),
            "per_sample": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=Path("artifacts/raw-models-native-v2")
    )
    parser.add_argument(
        "--references", type=Path, default=Path("data/raw-native-references")
    )
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
