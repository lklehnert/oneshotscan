"""Separate unchanged-config framed freeze and fixed local fold-0001 audit."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from research.raw_v3_physical.line_bundle import (
    LineBundleConfig, refine_line_bundle, rotate_uv, uv_lattice,
)
from scripts.probe_raw_v3_physical import SOURCE_FILES, distribution, sha256, verify_freeze
from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.pipeline.raw_scan import render_raw, sample_grid


PHOTO = Path("data/warpdoc-check-v2/image/fold/0001.jpg")
FRAMED_MAP = Path("artifacts/raw-production-warpdoc-v2/fold-0001/framed/backward-map.npz")
EXTRA_SOURCES = (
    "research/raw_v3_physical/fold_diagnostic.py",
    "research/raw_v3_physical/fold_protocol.md",
)


def frozen_source_hashes():
    return {path: sha256(path) for path in SOURCE_FILES + EXTRA_SOURCES}


def freeze(args):
    verify_freeze(args.main)
    if (args.main / "report.json").exists():
        raise ValueError("Additional framed arm must be frozen before any new scores")
    args.output.mkdir(parents=True, exist_ok=False)
    photo = read_rgb(PHOTO)
    with np.load(FRAMED_MAP, allow_pickle=False) as saved:
        baseline, output_hw = saved["xy"].copy(), saved["output_hw"].copy()
        if str(saved["grid_alignment"]) != "endpoints":
            raise ValueError("Expected frozen v2 endpoint map")
    result = refine_line_bundle(photo, baseline, output_hw)
    map_path = args.output / "maps.npz"
    np.savez_compressed(map_path, baseline=baseline, refined=result.xy, output_hw=output_hw)
    tracks = {f"axis{axis}_track{index:03d}": track
              for axis, axis_tracks in enumerate(result.tracks)
              for index, track in enumerate(axis_tracks)}
    np.savez_compressed(args.output / "observed-tracks.npz", **tracks)
    preview_hw = np.maximum(32, np.rint(output_hw * 1000 / output_hw.max())).astype(int)
    images = {}
    for name, grid in (("baseline", baseline), ("refined", result.xy)):
        image, _ = render_raw(photo, grid, tuple(preview_hw))
        path = args.output / (name + "-original-sample.png")
        write_rgb(path, image)
        images[path.name] = sha256(path)
    receipt = {
        "complete": True, "captures": 1, "id": "fold-0001", "baseline": "framed",
        "all_65_balanced_already_frozen": True, "references_opened": False,
        "config": asdict(LineBundleConfig()), "diagnostics": result.diagnostics,
        "source_sha256": frozen_source_hashes(), "photo_sha256": sha256(PHOTO),
        "input_map_sha256": sha256(FRAMED_MAP), "maps_sha256": sha256(map_path),
        "tracks_sha256": sha256(args.output / "observed-tracks.npz"),
        "main_receipt_sha256": sha256(args.main / "freeze.json"), "previews": images,
    }
    write_json(args.output / "freeze.json", receipt)
    print(json.dumps({"status": result.diagnostics["status"], "axes": result.diagnostics["axes"]}))


def verify(args):
    _, records = verify_freeze(args.main)
    receipt = json.loads((args.output / "freeze.json").read_text())
    expected = {
        "source_sha256": frozen_source_hashes(), "photo_sha256": sha256(PHOTO),
        "input_map_sha256": sha256(FRAMED_MAP), "maps_sha256": sha256(args.output / "maps.npz"),
        "tracks_sha256": sha256(args.output / "observed-tracks.npz"),
        "main_receipt_sha256": sha256(args.main / "freeze.json"),
    }
    if not receipt["complete"] or any(receipt[key] != value for key, value in expected.items()):
        raise ValueError("Additional framed freeze is inconsistent")
    for filename, digest in receipt["previews"].items():
        if sha256(args.output / filename) != digest:
            raise ValueError("A frozen framed preview changed")
    record = next(row for row in records if row["dataset"] == "warpdoc" and row["id"] == "fold-0001")
    return receipt, record


def spatial_tiles(uv, supported):
    """Fixed 3x3 framed-baseline membership, with no residual-based selection."""
    cells = np.full(len(uv), -1, dtype=int)
    valid = supported & np.isfinite(uv).all(-1) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
    indices = np.minimum((uv[valid] * 3).astype(int), 2)
    cells[valid] = indices[:, 1] * 3 + indices[:, 0]
    return cells


def labeled_contact_sheet(images, path):
    """Display-only RGB panel; individual direct-source renderings stay intact."""
    panels = []
    for label, image in images:
        scale = min(720 / image.shape[0], 540 / image.shape[1])
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        thumbnail = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        panel = np.ones((760, 560, 3), dtype=np.float32)
        panel[40:40 + size[1], 10:10 + size[0]] = thumbnail
        cv2.putText(panel, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0.1, 0.1, 0.1), 1)
        panels.append(panel)
    write_rgb(path, np.concatenate(panels, axis=1))


def analyze(args):
    receipt, balanced_record = verify(args)
    report_path = args.output / "local-report.json"
    if report_path.exists():
        raise FileExistsError("Refusing to overwrite local diagnostics")
    # All inference maps in both receipts were persisted before this import
    # and before the first reference image is opened.
    from oneshotscan.evaluation.paired_geometry import (
        affine_gauge_errors, common_correspondences, invert_grid,
    )

    photo = read_rgb(PHOTO)
    reference_path = Path("data/warpdoc-check-v2/digital/fold/0001.jpg")
    reference = read_rgb(reference_path)
    source_xy, reference_xy = common_correspondences(photo, reference)
    methods, output_sizes, track_files = {}, {}, {}
    for family, path in (
        ("balanced", args.main / balanced_record["prediction_file"]),
        ("framed", args.output / "maps.npz"),
    ):
        with np.load(path, allow_pickle=False) as arrays:
            for name in ("baseline", "refined"):
                methods[family + "-" + name] = arrays[name].copy()
                output_sizes[family + "-" + name] = arrays["output_hw"].copy()
        track_files[family] = path.parent / "observed-tracks.npz"
    coordinates, support, residuals = {}, {}, {}
    arrays = {"source_xy": source_xy, "reference_xy": reference_xy}
    for name, grid in methods.items():
        coordinates[name], support[name] = invert_grid(grid, source_xy)
        error, evaluation, calibration = affine_gauge_errors(
            coordinates[name], support[name], reference_xy, reference.shape[:2]
        )
        residuals[name] = error
        arrays[name + "_uv"], arrays[name + "_errors"] = coordinates[name], error
    membership = spatial_tiles(coordinates["framed-baseline"], support["framed-baseline"])
    heldout_tiles = membership[evaluation]
    arrays["evaluation_indices"], arrays["calibration_indices"] = evaluation, calibration
    arrays["heldout_tiles"] = heldout_tiles
    local = []
    for tile in range(-1, 9):
        selected = heldout_tiles == tile
        local.append({"tile": "unassigned" if tile < 0 else [tile // 3, tile % 3],
                      "heldout_matches": int(selected.sum()),
                      "methods": {name: distribution(error[selected]) for name, error in residuals.items()}})
    np.savez_compressed(args.output / "local-errors.npz", **arrays)
    full_images, crop_images, overlays = [], [], []
    for name, grid in methods.items():
        output_hw = output_sizes[name]
        preview_hw = np.maximum(32, np.rint(output_hw * 1000 / output_hw.max())).astype(int)
        image, _ = render_raw(photo, grid, tuple(preview_hw))
        full_images.append((name, image))
        crop_uv = uv_lattice((45, 31)) * [0.70, 0.50] + [0.15, 0.25]
        crop_grid = sample_grid(grid, crop_uv)
        crop_hw = (600, max(32, round(600 * output_hw[1] / output_hw[0] * 1.4)))
        crop, _ = render_raw(photo, crop_grid, crop_hw)
        write_rgb(args.output / (name + "-interior-original-sample.png"), crop)
        crop_images.append((name, crop))
        if name.endswith("baseline"):
            overlay = image.copy()
            with np.load(track_files[name.split("-")[0]], allow_pickle=False) as tracks:
                for key in tracks.files:
                    if "_track" not in key:
                        continue
                    turns = int(key[4])
                    points = rotate_uv(tracks[key], -turns) * (np.array(preview_hw[::-1]) - 1)
                    cv2.polylines(overlay, [np.rint(points).astype(np.int32)], False, (0.9, 0.08, 0.1), 1)
            write_rgb(args.output / (name + "-observed-lines-overlay.png"), overlay)
            overlays.append((name + " observed ridges", overlay))
    labeled_contact_sheet(full_images, args.output / "four-arm-full-contact-sheet.png")
    labeled_contact_sheet(crop_images, args.output / "four-arm-interior-contact-sheet.png")
    labeled_contact_sheet(overlays, args.output / "observed-line-contact-sheet.png")
    report = {
        "capture": "fold-0001", "role": "explicitly user-consumed development failure diagnostic",
        "reference_sha256": sha256(reference_path), "common_matches": len(source_xy),
        "heldout_matches": len(evaluation), "calibration_matches": len(calibration),
        "metric": "noisy common-SIFT reference-diagonal residual; calibration-only affine gauge, not dense truth",
        "membership": "fixed 3x3 framed baseline material tiles; identical source matches in each arm",
        "fixed_interior_crop_uv": [[0.15, 0.25], [0.85, 0.75]],
        "diagnostics": {"balanced": balanced_record["diagnostics"], "framed": receipt["diagnostics"]},
        "exact_identity": {family: bool(np.array_equal(methods[family + "-baseline"], methods[family + "-refined"]))
                           for family in ("balanced", "framed")},
        "global": {name: distribution(error) for name, error in residuals.items()},
        "local_3x3": local,
    }
    write_json(report_path, report)
    print(json.dumps({key: report[key] for key in ("common_matches", "heldout_matches", "exact_identity", "global")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "analyze"))
    parser.add_argument("--main", type=Path, default=Path("artifacts/raw-v3-physical/probe"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/raw-v3-physical/fold-framed"))
    arguments = parser.parse_args()
    cv2.setNumThreads(1)
    (freeze if arguments.stage == "freeze" else analyze)(arguments)
