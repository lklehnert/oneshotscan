"""Separate fixed coarse GeoTr control, predicted-page diagnostics and replay."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.geometry.rgb_grid import RGBGridPredictor
from oneshotscan.pipeline.raw_scan import render_raw, sample_grid
from research.geo_transformer_v4.checkpoint import load_strict, sha256
from research.geo_transformer_v4.predictor import (
    SEG_SHA256,
    align_to_predicted_anchor,
    prepare_rgb,
)
from research.geo_transformer_v4.vendor.seg import U2NETP
from scripts.compare_raw_v3_learning import load_map, score, store_map, verify_freeze
from scripts.compare_raw_v4_geotr import source_identities as dense_source_identities


PROTOCOL = Path("docs/raw-v4-geotr-coarse-protocol.md")
DENSE = Path("artifacts/raw-v4-geotr/regression-v1")
DENSE_FREEZE_SHA256 = "e587607632f222997121f5c6b2e5ec11da6eb85d0a0ed41a52c8832641332f51"
ARMS = ("geotr-coarse", "geotr-coarse-uvdoc-chart")
METHODS = ("balanced", "framed", *ARMS)


def source_identities():
    paths = [Path(__file__), PROTOCOL, Path("tests/test_raw_v4_geotr_coarse.py")]
    return {
        **dense_source_identities(),
        **{str(path): sha256(path) for path in paths},
    }


def coarse_map(analysis_xy, source_hw):
    """Published native coordinate field, explicitly evaluated at endpoint nodes."""
    analysis_xy = np.asarray(analysis_xy, dtype=np.float32)
    if analysis_xy.shape != (288, 288, 2) or not np.isfinite(analysis_xy).all():
        raise ValueError("Expected finite 288x288 analysis coordinates")

    height, width = source_hw
    if min(height, width) < 2:
        raise ValueError("Source dimensions must exceed one pixel")

    normalized = (2 * (analysis_xy / 286.8) - 1) * 0.99
    native = cv2.resize(normalized, (width, height), interpolation=cv2.INTER_LINEAR)
    native = cv2.blur(native, (3, 3))
    values = sample_grid(
        native,
        uv_lattice((45, 31)),
        alignment="opencv",
        output_hw=source_hw,
    )
    return (values + 1) * 0.5 * [width - 1, height - 1]


def jacobian_statistics(grid):
    top = grid[:-1, 1:] - grid[:-1, :-1]
    bottom = grid[1:, 1:] - grid[1:, :-1]
    left = grid[1:, :-1] - grid[:-1, :-1]
    right = grid[1:, 1:] - grid[:-1, 1:]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    determinants = np.stack(
        [cross(top, left), cross(top, right), cross(bottom, left), cross(bottom, right)]
    )
    rejected = np.any(determinants <= 1e-8, axis=0)
    return {
        "minimum_four_corner_jacobian": float(determinants.min()),
        "unsafe_cells": int(rejected.sum()),
        "cells": int(rejected.size),
        "unsafe_cell_fraction": float(rejected.mean()),
    }


def edge_lattices():
    t = np.linspace(0, 1, 101)
    zero, one = np.zeros_like(t), np.ones_like(t)
    return {
        "top": np.stack([t, zero], axis=-1),
        "right": np.stack([one, t], axis=-1),
        "bottom": np.stack([t, one], axis=-1),
        "left": np.stack([zero, t], axis=-1),
    }


def mask_boundary(probability):
    foreground = probability > 0.5
    eroded = cv2.erode(
        foreground.astype(np.uint8),
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return foreground, foreground & ~eroded.astype(bool)


def source_to_mask(xy, source_hw):
    height, width = source_hw
    return (xy + 0.5) * [288 / width, 288 / height] - 0.5


def localization(grid, alignment, probability, source_hw, output_hw):
    """Predicted-mask agreement only; never an annotation or acceptance gate."""
    foreground, boundary = mask_boundary(probability)
    distance = None
    if boundary.any():
        distance = cv2.distanceTransform(
            (~boundary).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

    def sample(lattice):
        xy = sample_grid(grid, lattice, alignment=alignment, output_hw=output_hw)
        height, width = source_hw
        supported = (
            (xy[..., 0] >= 0)
            & (xy[..., 0] <= width - 1)
            & (xy[..., 1] >= 0)
            & (xy[..., 1] <= height - 1)
        )
        mask_xy = np.clip(source_to_mask(xy, source_hw), 0, 287)
        p = bilinear_samples(probability, mask_xy)[0]
        p = np.where(supported, p, 0)
        result = {
            "samples": int(p.size),
            "photo_support_fraction": float(supported.mean()),
            "predicted_foreground_fraction": float((p > 0.5).mean()),
            "mean_predicted_foreground_probability": float(p.mean()),
        }
        if distance is not None and supported.any():
            distances = bilinear_samples(distance, mask_xy)[0][supported]
            result.update(
                boundary_distance_samples=int(distances.size),
                mean_predicted_boundary_distance_mask_px=float(distances.mean()),
                p95_predicted_boundary_distance_mask_px=float(
                    np.quantile(distances, 0.95)
                ),
            )
        else:
            result.update(
                boundary_distance_samples=0,
                mean_predicted_boundary_distance_mask_px=None,
                p95_predicted_boundary_distance_mask_px=None,
            )
        return result, xy

    interior, _ = sample(uv_lattice((121, 81)))
    edges, edge_xy = {}, {}
    for name, lattice in edge_lattices().items():
        edges[name], edge_xy[name] = sample(lattice)

    outline = np.concatenate(
        [
            edge_xy["top"],
            edge_xy["right"],
            edge_xy["bottom"][::-1],
            edge_xy["left"][::-1],
        ]
    )
    mask_outline = source_to_mask(outline, source_hw)
    polygon = np.zeros((288, 288), dtype=np.uint8)
    if not np.isfinite(mask_outline).all() or np.abs(mask_outline).max() > 1e7:
        raise ValueError("Diagnostic polygon coordinates exceed safe raster bounds")

    cv2.fillPoly(polygon, [np.rint(mask_outline).astype(np.int32)], 1)
    enclosed = polygon.astype(bool)
    overlap = int((enclosed & foreground).sum())
    area = int(enclosed.sum())
    foreground_area = int(foreground.sum())
    return {
        "predicted_mask_not_ground_truth": True,
        "interior": interior,
        "edges": edges,
        "polygon": {
            "area_mask_pixels": area,
            "predicted_foreground_pixels": foreground_area,
            "enclosed_predicted_foreground_recall": (
                overlap / foreground_area if foreground_area else None
            ),
            "enclosed_background_fraction": 1 - overlap / area if area else None,
        },
    }


def overlay(path, photo, grid, probability):
    """Labeled source-image diagnostic, deliberately separate from raw scans."""
    height, width = photo.shape[:2]
    scale = min(1, 1000 / max(height, width))
    image = cv2.resize(
        np.rint(photo * 255).astype(np.uint8),
        (round(width * scale), round(height * scale)),
    )
    _, boundary = mask_boundary(probability)
    contours, _ = cv2.findContours(
        boundary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        xy = (contour[:, 0].astype(float) + 0.5) * [width / 288, height / 288] - 0.5
        points = np.rint((xy + 0.5) * scale - 0.5).astype(np.int32)
        cv2.polylines(image, [points], True, (0, 255, 0), 1)

    points = np.rint((grid + 0.5) * scale - 0.5).astype(np.int32)
    for line in [*points, *points.transpose(1, 0, 2)]:
        cv2.polylines(image, [np.ascontiguousarray(line)], False, (255, 0, 255), 1)

    cv2.putText(
        image,
        "DIAGNOSTIC: green predicted mask; magenta grid",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 0, 0),
        1,
    )
    Image.fromarray(image).save(path)


def verify_sources(output):
    expected = json.loads((output / "source-freeze.json").read_text())
    if source_identities() != expected:
        raise ValueError("Frozen source/protocol identities changed")


def persist_map(directory, photo, grid, alignment, render):
    """Keep proposals even when the unchanged canvas/render validation fails."""
    try:
        return store_map(directory, photo, grid, alignment, render)
    except ValueError as exc:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "backward-map.npz"
        if not path.exists():
            np.savez_compressed(
                path,
                xy=grid,
                output_hw=np.asarray((0, 0)),
                grid_alignment=alignment,
            )
        return str(exc)


def freeze(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Actual CUDA required; no CPU model fallback")

    probe = torch.arange(16, device="cuda", dtype=torch.float32).reshape(4, 4)
    product = probe @ probe.T
    torch.cuda.synchronize()
    if product.device.type != "cuda" or product[0, 0].item() != 14:
        raise RuntimeError("Actual CUDA matmul preflight failed")

    dense = verify_freeze(DENSE)
    if sha256(DENSE / "freeze.json") != DENSE_FREEZE_SHA256:
        raise ValueError("Original dense freeze changed")

    old_sources = json.loads((DENSE / "source-freeze.json").read_text())
    if dense_source_identities() != old_sources:
        raise ValueError("Original dense source identities changed")

    sources = source_identities()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    write_json(args.output / "source-freeze.json", sources)

    segmentation = U2NETP(3, 1)
    segmentation_receipt = load_strict(
        segmentation, "artifacts/models/seg.pth", SEG_SHA256, "model."
    )
    segmentation.to("cuda").eval()
    anchor = RGBGridPredictor("artifacts/models/uvdoc.pkl", device="cuda")
    checkpoints = dict(dense["checkpoints"])
    write_json(args.output / "checkpoints-before-inference.json", checkpoints)
    records = []

    for old in dense["per_sample"]:
        photo = read_rgb(old["image"])
        rgb8 = np.rint(photo * 255).astype(np.uint8)

        directory = args.output / old["dataset"] / old["id"]
        directory.mkdir(parents=True)

        with torch.inference_mode():
            probability = segmentation(prepare_rgb(rgb8).to("cuda"))[0]
            probability = probability[0, 0].cpu().numpy().astype(np.float32)
            anchor_prediction = anchor.predict_frame(photo)
        if probability.shape != (288, 288) or not np.isfinite(probability).all():
            raise ValueError("Invalid segmentation probability field")

        np.savez_compressed(
            directory / "predicted-page.npz",
            probability=probability,
            foreground=probability > 0.5,
            anchor_xy=anchor_prediction["xy"],
            anchor_alignment=anchor_prediction.get("grid_alignment", "endpoints"),
        )
        old_raw = old["methods"]["geotr"]
        analysis_path = (DENSE / old_raw["map_file"]).parent / "analysis-map.npz"
        with np.load(analysis_path, allow_pickle=False) as saved:
            coarse = coarse_map(saved["xy"], photo.shape[:2])
        dense_grid, _ = load_map(DENSE, old_raw)
        registered, registration = align_to_predicted_anchor(
            coarse,
            anchor_prediction["xy"],
            anchor_prediction.get("grid_alignment", "endpoints"),
        )

        row = {
            key: old[key]
            for key in ("dataset", "id", "image", "file_sha256", "source_hw")
        }
        row.update(
            methods={},
            inherited_analysis_file=str(analysis_path),
            inherited_analysis_sha256=sha256(analysis_path),
            dense_failure=old_raw["failure"],
            dense_jacobian=jacobian_statistics(dense_grid),
            segmentation_receipt=segmentation_receipt,
        )
        render = old["dataset"] != "uvdoc" or old["id"] in {
            "00000",
            "00001",
            "00002",
            "00003",
        }

        for name in METHODS:
            target = directory / name
            original = old["methods"].get(name)
            if original is not None and original["map_file"] is None:
                row["methods"][name] = dict(original)
                continue

            if original is not None:
                grid, alignment = load_map(DENSE, original)
            else:
                grid = coarse if name == ARMS[0] else registered
                alignment = "endpoints"

            failure = persist_map(target, photo, grid, alignment, render)
            with np.load(target / "backward-map.npz", allow_pickle=False) as saved:
                output_hw = tuple(saved["output_hw"])
            diagnostic_hw = output_hw if min(output_hw) >= 2 else (1200, 1200)
            diagnostic = localization(
                grid, alignment, probability, photo.shape[:2], diagnostic_hw
            )
            write_json(target / "localization.json", diagnostic)
            overlay(target / "localization-overlay.png", photo, grid, probability)

            row["methods"][name] = {
                "failure": failure,
                "map_file": str((target / "backward-map.npz").relative_to(args.output)),
                "diagnostics": {
                    "jacobian": jacobian_statistics(grid),
                    **(registration if name == ARMS[1] else {}),
                },
            }

        records.append(row)
        print(
            old["dataset"],
            old["id"],
            {n: m["failure"] for n, m in row["methods"].items()},
            flush=True,
        )

    if source_identities() != sources:
        raise ValueError("Sources changed during freeze")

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
            "prior_dense_results_consumed": True,
            "chart": "fixed native chart; separate source-only predicted-anchor arm",
            "checkpoints": checkpoints,
            "inherited_dense_freeze_sha256": DENSE_FREEZE_SHA256,
            "per_sample": records,
            "files_sha256": files,
            "cuda": {
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0),
                "matmul": product.cpu().tolist(),
            },
        },
    )


def audit(args):
    verify_sources(args.output)
    receipt = verify_freeze(args.output)
    dense = verify_freeze(DENSE)
    assert sha256(DENSE / "freeze.json") == DENSE_FREEZE_SHA256

    originals = {(r["dataset"], r["id"]): r for r in dense["per_sample"]}
    counts = {
        "cases": 0,
        "controls": 0,
        "coordinate_replays": 0,
        "localization_replays": 0,
        "rgb_replays": 0,
    }
    for row in receipt["per_sample"]:
        old = originals[row["dataset"], row["id"]]
        photo = read_rgb(row["image"])
        directory = args.output / row["dataset"] / row["id"]
        old_grid, _ = load_map(DENSE, old["methods"]["geotr"])
        assert row["dense_failure"] == old["methods"]["geotr"]["failure"]
        assert row["dense_jacobian"] == jacobian_statistics(old_grid)

        assert (
            sha256(row["inherited_analysis_file"]) == row["inherited_analysis_sha256"]
        )
        with np.load(row["inherited_analysis_file"], allow_pickle=False) as saved:
            coarse = coarse_map(saved["xy"], photo.shape[:2])
        with np.load(directory / "predicted-page.npz", allow_pickle=False) as saved:
            probability = saved["probability"].copy()
            np.testing.assert_array_equal(saved["foreground"], probability > 0.5)
            registered, registration = align_to_predicted_anchor(
                coarse, saved["anchor_xy"], str(saved["anchor_alignment"])
            )
        for name, expected in zip(ARMS, (coarse, registered)):
            actual, _ = load_map(args.output, row["methods"][name])
            np.testing.assert_array_equal(actual, expected)
            counts["coordinate_replays"] += 1
        for key, value in registration.items():
            assert row["methods"][ARMS[1]]["diagnostics"][key] == value

        for name in METHODS:
            method = row["methods"][name]
            if name in ("balanced", "framed"):
                assert method["failure"] == old["methods"][name]["failure"]
                counts["controls"] += 1
            if method["map_file"] is None:
                assert method["failure"] is not None
                continue

            grid, alignment = load_map(args.output, method)
            if name in ("balanced", "framed"):
                expected, old_alignment = load_map(DENSE, old["methods"][name])
                np.testing.assert_array_equal(grid, expected)
                assert alignment == old_alignment
            target = (args.output / method["map_file"]).parent
            with np.load(target / "backward-map.npz", allow_pickle=False) as saved:
                output_hw = tuple(saved["output_hw"])
            diagnostic_hw = output_hw if min(output_hw) >= 2 else (1200, 1200)
            actual_diagnostic = localization(
                grid, alignment, probability, photo.shape[:2], diagnostic_hw
            )
            assert actual_diagnostic == json.loads(
                (target / "localization.json").read_text()
            )
            assert jacobian_statistics(grid) == method["diagnostics"]["jacobian"]
            counts["localization_replays"] += 1
            if (target / "scan.png").exists():
                image, valid = render_raw(photo, grid, output_hw, alignment=alignment)
                np.testing.assert_array_equal(
                    np.asarray(Image.open(target / "scan.png")),
                    np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8),
                )
                np.testing.assert_array_equal(
                    np.asarray(Image.open(target / "valid.png")) > 0, valid
                )
                counts["rgb_replays"] += 1
        counts["cases"] += 1
    write_json(
        args.output.parent / "audit.json",
        {
            "passed": True,
            **counts,
            "freeze_sha256": sha256(args.output / "freeze.json"),
        },
    )
    print(counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "audit"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/raw-v4-geotr/coarse-control/regression-v1"),
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    if args.action == "freeze":
        freeze(args)
    elif args.action == "audit":
        audit(args)
    else:
        verify_sources(args.output)
        score(args)


if __name__ == "__main__":
    main()
