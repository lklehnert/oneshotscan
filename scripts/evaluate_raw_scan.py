"""Reproduce raw-scanner geometry checks on all 50 UVDoc benchmark samples.

Downloads are explicit (--fetch), bounded, data-only and resumable. Annotation
arrays are opened only AFTER RGB-only inference. No parameter fitting/training.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np
import torch

from oneshotscan.data.io import load_mat_array, read_rgb, write_json, write_rgb
from oneshotscan.data.remote_zip import RangeReader, UVDOC_BENCHMARK_URL, read_member
from oneshotscan.pipeline.raw_scan import (
    RawScanner,
    check_grid,
    render_raw,
    sample_grid,
    save_raw_scan,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    receipt = []
    with RangeReader(url=UVDOC_BENCHMARK_URL, budget_bytes=160 * 1024**2) as reader:
        with zipfile.ZipFile(reader) as archive:
            members = [
                item
                for item in archive.infolist()
                if re.fullmatch(
                    r"UVDoc_benchmark/(img/\d{5}\.png|metadata_sample/\d{5}\.json|"
                    r"grid2d/(?:09|11)_\d{5}_1_0_0\.mat)",
                    item.filename,
                )
            ]
            if len(members) != 150:
                raise ValueError(
                    "Expected exactly 50 images, sample metadata and grids"
                )
            for item in sorted(members, key=lambda entry: entry.header_offset):
                path = root.joinpath(*Path(item.filename).parts[1:])
                if not path.is_file() or path.stat().st_size != item.file_size:
                    data = read_member(archive, item.filename)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                # Reusing local data is recorded; exact member CRC is checked too.
                import zlib

                if zlib.crc32(path.read_bytes()) != item.CRC:
                    raise ValueError(f"Local member CRC mismatch: {path}")
                receipt.append({"member": item.filename, "sha256": sha256(path)})
        write_json(
            root / "receipt.json",
            {
                "url": UVDOC_BENCHMARK_URL,
                "etag": reader.etag,
                "charged_bytes": reader.charged_bytes,
                "members": receipt,
            },
        )


def stats(values):
    values = np.asarray(values)
    return {"median": float(np.median(values)), "p95": float(np.quantile(values, 0.95))}


def homography_grid(xy, uv):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    transform = cv2.getPerspectiveTransform(
        np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
        corners.astype(np.float32),
    )
    return cv2.perspectiveTransform(uv.reshape(1, -1, 2), transform).reshape(uv.shape)


def compare(root, checkpoint, output, device, crop="none"):
    output.mkdir(parents=True, exist_ok=False)
    scanner = RawScanner(checkpoint, device=device)
    methods = [
        "uvdoc_raw",
        "same_predicted_corners_homography",
        "oracle_corners_homography",
    ]
    errors = {name: [] for name in methods}
    records = []
    for number in range(50):
        identifier = f"{number:05d}"
        photo = read_rgb(root / "img" / f"{identifier}.png")
        result, failure = None, None
        # Do not provide metadata, labels, masks, camera or dimensions to scanner.
        try:
            result = scanner.scan(photo, long_edge=1200, crop=crop)
        except ValueError as error:
            failure = str(error)
        # Labels enter only the scorer, never inference or result selection.
        metadata = json.loads(
            (root / "metadata_sample" / f"{identifier}.json").read_text()
        )
        reference = load_mat_array(
            root / "grid2d" / (metadata["geom_name"] + ".mat"), "grid2d"
        )
        reference = np.asarray(reference, dtype=np.float64)[::2, ::2]
        if reference.shape != (45, 31, 2):
            raise ValueError(f"Unexpected reference layout: {reference.shape}")
        u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 45))
        uv = np.stack([u, v], axis=-1)
        penalty = float(np.hypot(*photo.shape[:2]))
        oracle = np.linalg.norm(homography_grid(reference, uv) - reference, axis=-1)
        arrays = {methods[2]: oracle}
        record = {
            "id": identifier,
            "image_sha256": sha256(root / "img" / f"{identifier}.png"),
            "failure": failure,
            "reference_geometry": metadata["geom_name"],
        }
        if result is None:
            for method in methods[:2]:
                arrays[method] = np.full(reference.shape[:2], penalty)
        else:
            candidates = [sample_grid(np.rot90(result["xy"], k), uv) for k in range(4)]
            # Metric-only material-chart gauge; does NOT claim reading orientation.
            k = int(
                np.argmin(
                    [
                        np.median(np.linalg.norm(x - reference, axis=-1))
                        for x in candidates
                    ]
                )
            )
            aligned = candidates[k]
            raw = np.linalg.norm(aligned - reference, axis=-1)
            planar = np.linalg.norm(homography_grid(aligned, uv) - reference, axis=-1)
            h, w = photo.shape[:2]
            unsupported = (
                (aligned[..., 0] < 0)
                | (aligned[..., 0] > w - 1)
                | (aligned[..., 1] < 0)
                | (aligned[..., 1] > h - 1)
            )
            raw[unsupported] = penalty
            arrays[methods[0]], arrays[methods[1]] = raw, planar
            record.update(
                {
                    "metric_only_quarter_turns": k,
                    "seconds": result["diagnostics"]["seconds"],
                    "photo_bounds_valid_fraction": result["diagnostics"][
                        "photo_bounds_valid_fraction"
                    ],
                    "unsupported_grid_points": int(unsupported.sum()),
                }
            )
            np.savez_compressed(
                output / f"{identifier}-grid.npz", xy=result["xy"], aligned=aligned
            )
            if number in {1, 16, 23, 41}:
                save_raw_scan(output / identifier, result)
                write_rgb(output / identifier / "input.png", photo)
                planar_xy = homography_grid(result["xy"], uv)
                try:
                    planar_image, _ = render_raw(
                        photo, planar_xy, result["image"].shape[:2]
                    )
                    write_rgb(output / identifier / "same-corners.png", planar_image)
                except ValueError:
                    pass
                replay, mask = render_raw(
                    photo, result["xy"], result["image"].shape[:2]
                )
                record["float_replay_max_abs"] = float(
                    np.max(np.abs(replay - result["image"]))
                )
                record["valid_replay_exact"] = bool(
                    np.array_equal(mask, result["valid"])
                )
        for method in methods:
            errors[method].extend(arrays[method].ravel().tolist())
            record[method] = stats(arrays[method])
        np.savez_compressed(output / f"{identifier}-errors.npz", **arrays)
        records.append(record)
        print(identifier, record[methods[0]], failure, flush=True)
    report = {
        "schema": "oneshotscan-raw-uvdoc-benchmark-v1",
        "captures": 50,
        "checkpoint_sha256": sha256(checkpoint),
        "device": device,
        "inputs": "RGB only, no camera/labels/page size; default rotation and arc-length aspect",
        "analysis_crop": crop,
        "geometry_metric": "Euclidean source-photo pixels at the 45x31 official grid nodes",
        "annotation_convention": "zero-based xy; MATLAB dimension order decoded by data.io.load_mat_array",
        "orientation": "best C4 material-chart gauge in scoring only; reading orientation not measured",
        "failures": "all captures retained; rejected maps or out-of-photo UVDoc nodes receive image-diagonal penalty",
        "baselines": "same predicted corners isolates nonplanarity; oracle corners is annotation-assisted and NOT deployable",
        "data_note": "UVDoc benchmark combines real measured paper geometry with composited texture/background; not 50 uncontrolled phone photos",
        "training_note": "Published UVDoc weights trained on Doc3D+UVDoc. No new training/selection here; not new SOTA or subpixel evidence.",
        "summary": {name: stats(values) for name, values in errors.items()},
        "rejected": sum(row["failure"] is not None for row in records),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw-scan-benchmark"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/models/uvdoc.pkl")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/raw-scan-benchmark")
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--crop", choices=["auto", "none"], default="none")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.fetch:
        fetch(args.data)
    compare(args.data, args.checkpoint, args.output, args.device, args.crop)
