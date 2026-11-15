"""Apply the fixed RGB-boundary hypothesis to already frozen geometry maps.

No model inference or reference is needed. UVDoc references are opened only
after ALL new maps have been persisted. Native/WarpDoc scoring stays separate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.boundary_refinement import refine_boundary_grid
from oneshotscan.pipeline.raw_scan import (
    check_grid,
    output_size,
    render_raw,
    save_raw_scan,
    source_digest,
)
from compare_raw_models import score_uvdoc


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    original = json.loads((args.predictions / "report.json").read_text())
    records = []
    for row in original["per_sample"]:
        source = Path(row["image"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["file_sha256"]:
            raise ValueError("Frozen inference input changed")
        photo = read_rgb(source)
        old_method = row["methods"][args.method]
        record = {key: value for key, value in row.items() if key != "methods"}
        start = time.perf_counter()
        failure = old_method["failure"]
        geometry = {}
        if failure is None:
            directory = args.predictions / row["id"] / args.method
            diagnostics = json.loads((directory / "diagnostics.json").read_text())
            if diagnostics["source_sha256"] != source_digest(photo):
                raise ValueError("Frozen decoded source changed")
            with np.load(directory / "backward-map.npz", allow_pickle=False) as saved:
                if str(saved["grid_alignment"]) != "endpoints":
                    raise ValueError("Boundary hypothesis requires endpoint geometry")
                # Only raw source coordinates enter refinement, never aligned labels.
                refined = refine_boundary_grid(photo, saved["xy"])
            geometry = refined.diagnostics
            xy = refined.xy
            check_grid(xy)
            hw = output_size(xy, 1200)
            image, valid = render_raw(photo, xy, hw)
            diagnostics.update(
                backend="fixed-rgb-boundary-on-" + args.method,
                geometry={"base": diagnostics["geometry"], "boundary": geometry},
                output_hw=list(hw),
                photo_bounds_valid_fraction=float(valid.mean()),
            )
            save_raw_scan(
                args.output / row["id"] / "boundary",
                {"xy": xy, "image": image, "valid": valid, "diagnostics": diagnostics},
            )
        record["methods"] = {
            "boundary": {
                "failure": failure,
                "geometry": geometry,
                "seconds_including_encoding": time.perf_counter() - start,
            }
        }
        records.append(record)
    report = {
        "schema": "fixed-boundary-on-frozen-maps-v2",
        "dataset": original["dataset"],
        "parent_predictions": str(args.predictions),
        "parent_method": args.method,
        "per_sample": records,
        "rejected": {
            "boundary": sum(
                x["methods"]["boundary"]["failure"] is not None for x in records
            )
        },
    }
    if original["dataset"] == "uvdoc":
        if args.references is None:
            raise ValueError("UVDoc scoring requires explicit --references")
        report["summary_source_px"] = score_uvdoc(
            args.references, args.output, records, ["boundary"]
        )
    write_json(args.output / "report.json", report)
    print(report.get("summary_source_px", report["rejected"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--method", default="conservative")
    parser.add_argument("--references", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
