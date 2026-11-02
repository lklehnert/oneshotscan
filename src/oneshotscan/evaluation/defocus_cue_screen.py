"""Falsification screen for RGB-only wavelength-dependent edge blur.

Optical features are frozen before geometry is used. Per-photo calibration
uses annotation-derived depth on one set of spatial quadrants and tests the
other quadrants, then swaps them. This is a cue diagnostic, not an RGB scanner.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.io import write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.geometry.camera_sheet import fit_camera_annotations
from oneshotscan.geometry.chromatic_defocus import EdgeBlurConfig, spectral_edge_blur
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.source_regions import TriangleTransfer


COMMON_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
SOURCE_FILES = (
    "geometry/chromatic_defocus.py",
    "geometry/contrast_outline.py",
    "geometry/camera_sheet.py",
    "geometry/source_regions.py",
    "data/native_rgb_data.py",
    "evaluation/defocus_cue_screen.py",
)


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {name: file_hash(package / name) for name in SOURCE_FILES}


def annotation_depth_at_points(xy, xyz, locations, image_hw):
    """Annotation-only central-camera depth in a per-photo projective gauge."""
    camera_fit = fit_camera_annotations(xyz, xy, image_hw)
    depth = camera_fit["depth"]

    if not camera_fit["supported"].all() or (depth <= 0).any():
        raise ValueError("The annotation camera does not have positive sheet depth")

    if float(camera_fit["errors"].max()) > 0.1:
        raise ValueError("The annotation camera exceeds 0.1 native-pixel residual")

    normalized_inverse_depth = np.median(depth) / depth
    values = np.repeat(normalized_inverse_depth.reshape(-1, 1), 2, axis=1)
    transfer = TriangleTransfer(
        xy.reshape(-1, 2), values, GridSpec(*xy.shape[:2]).triangles()
    )
    sampled, supported = transfer(locations)
    return (
        sampled[:, 0],
        supported,
        {
            "annotation_camera_error_source_px": distribution(
                camera_fit["errors"].reshape(-1)
            ),
            "depth_coordinate_frame": "annotation-camera projective depth divided by median depth",
            "depth_range_relative_to_median": [
                float((depth / np.median(depth)).min()),
                float((depth / np.median(depth)).max()),
            ],
            "physical_depth_identified": False,
        },
    )


def feature_designs(points, variances, image_hw):
    points = np.asarray(points, dtype=float)
    variances = np.asarray(variances, dtype=float)

    if points.shape != (len(variances), 2) or variances.shape[1:] != (3,):
        raise ValueError("Each spectral variance triplet needs one RGB-selected point")

    if not np.isfinite(points).all() or not np.isfinite(variances).all():
        raise ValueError("Point coordinates and spectral variances must be finite")

    position = points / np.asarray(image_hw[::-1])
    x, y = position.T
    position_terms = np.column_stack((x, y, x * x, x * y, y * y))
    differences = variances[:, [0, 2]] - variances[:, 1:2]
    return {
        "spectral_variance_differences": differences,
        "all_channel_variances": variances,
        "image_position_quadratic": position_terms,
        "image_position_plus_spectral_differences": np.column_stack(
            (position_terms, differences)
        ),
    }


def spatial_holdout(designs, target, points, image_hw):
    """Two-fold spatial calibration; all target use belongs to this diagnostic."""
    target = np.asarray(target, dtype=float)
    points = np.asarray(points, dtype=float)

    if (
        target.shape != (len(points),)
        or points.shape[1:] != (2,)
        or not np.isfinite(target).all()
    ):
        raise ValueError("Finite targets and RGB-selected locations must agree")

    if len(points) < 32:
        raise ValueError("At least 32 supported optical edges are required")

    height, width = image_hw
    split = (points[:, 0] >= width / 2) ^ (points[:, 1] >= height / 2)

    if min(int(split.sum()), int((~split).sum())) < 12:
        raise ValueError("Each spatial holdout half needs at least twelve edges")

    baseline = np.empty_like(target)
    predictions = {name: np.empty_like(target) for name in designs}

    for train_mask in (split, ~split):
        heldout = ~train_mask
        baseline[heldout] = target[train_mask].mean()

        for name, features in designs.items():
            features = np.asarray(features, dtype=float)

            if features.ndim != 2 or len(features) != len(target):
                raise ValueError("Every feature design must describe the same edge set")

            if not np.isfinite(features).all():
                raise ValueError("Calibration features must be finite")

            center = features[train_mask].mean(axis=0)
            scale = np.maximum(features[train_mask].std(axis=0), 1e-8)
            standardized = (features - center) / scale
            design = np.column_stack((np.ones(len(features)), standardized))
            coefficients, _, _, _ = np.linalg.lstsq(
                design[train_mask], target[train_mask], rcond=1e-5
            )
            predictions[name][heldout] = design[heldout] @ coefficients

    baseline_squared = float(np.sum((baseline - target) ** 2))
    errors = {name: predicted - target for name, predicted in predictions.items()}
    records = {}

    for name, residual in errors.items():
        squared = float(np.sum(residual**2))
        records[name] = {
            "heldout_edge_count": len(target),
            "absolute_relative_inverse_depth_error": distribution(np.abs(residual)),
            "sum_squared_error": squared,
            "constant_training_mean_sum_squared_error": baseline_squared,
            "r2_against_constant_training_mean": (
                1 - squared / baseline_squared if baseline_squared > 1e-16 else None
            ),
        }

    return records, errors, split


def draw_locations(photo, points):
    encoded = np.rint(photo * 255).astype(np.uint8)

    for x, y in np.rint(points).astype(int):
        cv2.circle(encoded, (int(x), int(y)), 2, (255, 0, 0), 1)

    return encoded.astype(np.float32) / 255


def screen(manifest, native_rgb_root, output, *, maximum_candidates=4096, limit=None):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("The spectral-blur screen needs a fresh output directory")

    configuration = EdgeBlurConfig(maximum_candidates=maximum_candidates)
    pages = RGBPages(manifest, "validation", seed=29)
    count = len(pages.entries) if limit is None else min(limit, len(pages.entries))

    if count < 1:
        raise ValueError("At least one native capture is required")

    before = source_hashes()
    records = []
    pooled = {}
    squared_errors = {}
    baseline_sums = {}
    started = time.monotonic()
    output.mkdir(parents=True)
    cv2.setNumThreads(2)

    with (output / "records.jsonl").open("x") as journal:
        for index in range(count):
            photo, _, xy, composition = native_validation_composition(
                pages, index, native_rgb_root, isotropic_augmentation=True
            )
            entry = pages.entries[index]
            record = {
                "id": entry["id"],
                "input_hw": list(photo.shape[:2]),
                "input_rgb_float_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
                "composition": composition,
            }

            try:
                measured = spectral_edge_blur(photo, configuration=configuration)
            except ValueError as exception:
                record.update(status="rgb_selection_failed", reason=str(exception))
            else:
                record["rgb_extraction"] = measured["diagnostics"]
                points = measured["points_source_px"]
                variances = measured["variance_source_px_squared"]
                record["selected_optical_edges"] = len(points)
                archive = output / f"{entry['id']}-optical-edges.npz"
                arrays = {
                    name: value
                    for name, value in measured.items()
                    if isinstance(value, np.ndarray) and name != "profiles_rgb"
                }

                if entry["id"] in COMMON_IDS:
                    arrays["profiles_rgb"] = measured["profiles_rgb"]
                    write_rgb(
                        output / f"{entry['id']}-actual-optical-edge-locations.png",
                        draw_locations(photo, points),
                    )

                if len(points) == 0:
                    record.update(status="insufficient_optical_edges")
                else:
                    try:
                        depth, supported, camera = annotation_depth_at_points(
                            xy, pages.samples[index]["xyz"], points, photo.shape[:2]
                        )
                        record["annotation_camera"] = camera
                        record["supported_optical_edges"] = int(supported.sum())
                        record["unsupported_optical_edges"] = int((~supported).sum())
                        arrays["annotation_inverse_depth"] = depth
                        arrays["annotation_support"] = supported
                        designs = feature_designs(
                            points[supported], variances[supported], photo.shape[:2]
                        )
                        calibration, errors, split = spatial_holdout(
                            designs,
                            depth[supported],
                            points[supported],
                            photo.shape[:2],
                        )
                    except ValueError as exception:
                        record.update(status="uncalibrated", reason=str(exception))
                    else:
                        arrays["supported_edge_calibration_half"] = split
                        record.update(status="calibrated", calibration=calibration)

                        for name, residual in errors.items():
                            arrays[f"{name}_heldout_inverse_depth_error"] = residual
                            pooled.setdefault(name, []).append(np.abs(residual))
                            squared_errors[name] = (
                                squared_errors.get(name, 0)
                                + calibration[name]["sum_squared_error"]
                            )
                            baseline_sums[name] = (
                                baseline_sums.get(name, 0)
                                + calibration[name][
                                    "constant_training_mean_sum_squared_error"
                                ]
                            )

                np.savez_compressed(archive, **arrays)
                record["optical_archive"] = {
                    "path": archive.name,
                    "sha256": file_hash(archive),
                }

            records.append(record)
            journal.write(json.dumps(record, allow_nan=False) + "\n")
            journal.flush()

            if (index + 1) % 21 == 0 or index + 1 == count:
                print(json.dumps({"screened_captures": index + 1}), flush=True)

    assert source_hashes() == before
    summary = {
        "captures": count,
        "calibrated_captures": sum(row["status"] == "calibrated" for row in records),
        "uncalibrated_captures": sum(row["status"] != "calibrated" for row in records),
        "selected_optical_edges": sum(
            row.get("selected_optical_edges", 0) for row in records
        ),
        "unsupported_optical_edges": sum(
            row.get("unsupported_optical_edges", 0) for row in records
        ),
        "calibration": {
            name: {
                "heldout_edges": sum(len(values) for values in residuals),
                "absolute_relative_inverse_depth_error": distribution(
                    np.concatenate(residuals)
                ),
                "pooled_r2_against_constant_training_mean": (
                    1 - squared_errors[name] / baseline_sums[name]
                    if baseline_sums[name] > 1e-16
                    else None
                ),
            }
            for name, residuals in pooled.items()
        },
        "wall_seconds": time.monotonic() - started,
    }
    report = {
        "schema": "oneshotscan-chromatic-defocus-native-screen-v1",
        "scope": "optical cue diagnostic with annotation-assisted per-photo calibration",
        "qualifies_scanner_accuracy": False,
        "extractor_input": "ordinary unmarked RGB only; no supplied camera metadata",
        "annotation_role": "camera fit and spatially held-out depth scores after edge extraction",
        "depth_units": "inverse annotation-camera depth normalized by its median",
        "blur_units": "native source-pixel squared channel spread",
        "unsupported_policy": "all captures and selected edges counted; only supported edges have depth targets",
        "manifest": str(manifest),
        "manifest_sha256": file_hash(manifest),
        "configuration": asdict(configuration),
        "source_sha256": before,
        "records": records,
        "summary": summary,
        "primary_sources": [
            "https://opg.optica.org/ao/abstract.cfm?uri=ao-52-29-7152",
            "https://arxiv.org/html/2311.13045v1",
        ],
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", path, file_hash(path))
    print("DIAGNOSTIC_SUMMARY", json.dumps(summary))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maximum-candidates", type=int, default=4096)
    parser.add_argument("--limit", type=int)
    screen(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
