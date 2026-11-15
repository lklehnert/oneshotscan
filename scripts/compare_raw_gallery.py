"""Compare the three fixed gallery photos on identical annotated native nodes.

This is a development diagnostic, not the historical 126-capture protocol.
Published weights may have trained on these geometries. All three cases and
both successful and unsuccessful changes are retained.
"""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from oneshotscan.data.io import load_mat_array, read_rgb, write_json
from oneshotscan.data.remote_zip import RangeReader, read_member
from oneshotscan.pipeline.raw_scan import (
    RawScanner,
    render_raw,
    sample_grid,
    save_raw_scan,
)

IDS = ["08_00010_1", "08_00018_1", "10_00041_1"]
GALLERY = Path("docs/examples/content-cyclic-native-v1")
OLD_REPORT = Path("docs/data/content-and-cyclic-v1/cyclic-native-report.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    receipts = []
    with RangeReader(budget_bytes=20 * 1024**2) as reader:
        with zipfile.ZipFile(reader) as archive:
            for identifier in IDS:
                name = f"UVDoc_raw/samples/grid2d/{identifier}.mat"
                data = read_member(archive, name)
                path = root / (identifier + ".mat")
                if path.exists() and path.read_bytes() != data:
                    raise ValueError("Existing annotation differs from upstream")
                path.write_bytes(data)
                receipts.append({"member": name, "sha256": digest(path)})
        write_json(
            root / "receipt.json",
            {
                "url": reader.url,
                "etag": reader.etag,
                "members": receipts,
                "charged_bytes": reader.charged_bytes,
            },
        )


def compare(root, output, checkpoint):
    output.mkdir(parents=True, exist_ok=False)
    scanner = RawScanner(checkpoint)
    old = json.loads(OLD_REPORT.read_text())
    gallery = json.loads((GALLERY / "gallery.json").read_text())
    records = []
    for identifier in IDS:
        image_path = GALLERY / (identifier + "-input.png")
        if digest(image_path) != gallery["inputs"][identifier]["sha256"]:
            raise ValueError("Gallery image changed")
        photo = read_rgb(image_path)
        results = {
            crop: scanner.scan(photo, long_edge=1200, crop=crop)
            for crop in ["none", "auto"]
        }
        for crop, result in results.items():
            save_raw_scan(output / f"{identifier}-{crop}", result)
        # The original annotations must be transformed by the recorded capture
        # composition; comparing them directly with gallery pixels is invalid.
        record = next(row for row in old["per_sample"] if row["id"] == identifier)
        composition = record["composition"]
        reference = load_mat_array(root / (identifier + ".mat"), "grid2d")
        height, width = composition["source_rgb_hw"]
        for _ in range(composition["quarter_turns_ccw"]):
            reference = np.stack([reference[..., 1], width - 1 - reference[..., 0]], -1)
            height, width = width, height
        transform = np.asarray(composition["affine"])
        reference = reference @ transform[:, :2].T + transform[:, 2]
        u, v = np.meshgrid(np.linspace(0, 1, 61), np.linspace(0, 1, 89))
        uv = np.stack([u, v], -1)
        with np.load(
            GALLERY / f"cyclic-{identifier}-raw.npz", allow_pickle=False
        ) as data:
            old_grid = data["grid"]
        grids = {
            "old_c4": old_grid,
            "raw_fullframe": results["none"]["xy"],
            "raw_auto": results["auto"]["xy"],
        }
        scores, arrays = {}, {"reference": reference}
        for name, grid in grids.items():
            predictions = [sample_grid(np.rot90(grid, k), uv) for k in range(4)]
            deviations = [np.linalg.norm(x - reference, axis=-1) for x in predictions]
            k = int(np.argmin([np.median(x) for x in deviations]))
            scores[name] = {
                "median": float(np.median(deviations[k])),
                "p95": float(np.quantile(deviations[k], 0.95)),
                "metric_only_turns": k,
            }
            arrays[name + "_errors"] = deviations[k]
            arrays[name + "_aligned"] = predictions[k]
        np.savez_compressed(output / (identifier + "-comparison.npz"), **arrays)
        replay, valid = render_raw(
            photo, results["auto"]["xy"], results["auto"]["image"].shape[:2]
        )
        records.append(
            {
                "id": identifier,
                "input_sha256": digest(image_path),
                "composition": composition,
                "scores_source_px": scores,
                "float_replay_max_abs": float(
                    np.max(np.abs(replay - results["auto"]["image"]))
                ),
                "valid_replay_exact": bool(
                    np.array_equal(valid, results["auto"]["valid"])
                ),
            }
        )
        print(identifier, scores, flush=True)
    write_json(
        output / "report.json",
        {
            "scope": "Three fixed development gallery inputs, not an independent holdout or full126 re-evaluation",
            "metric": "Same 89x61 measured nodes in composed source pixels; bilinear model grids, best C4 scorer gauge",
            "annotation_role": "scoring only; no labels in either new inference variant",
            "training_overlap": "Published UVDoc weights may have trained on these geometries",
            "old_baseline": str(GALLERY),
            "old_report_sha256": digest(OLD_REPORT),
            "per_sample": records,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references", type=Path, default=Path("data/raw-native-references")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/raw-gallery-final")
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/models/uvdoc.pkl")
    )
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.fetch:
        fetch(args.references)
    compare(args.references, args.output, args.checkpoint)
