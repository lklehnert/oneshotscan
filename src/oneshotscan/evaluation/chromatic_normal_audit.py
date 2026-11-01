"""Annotation-assisted normal calibration tests for frozen RGB color patches."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash, safe_path
from oneshotscan.evaluation.chromatic_reference_audit import patch_medians
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.chromatic_illumination import srgb_to_linear
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.render import Mesh, rasterize


def unit_vectors(values):
    values = np.asarray(values, dtype=float)
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)

    if not np.isfinite(values).all() or (lengths <= 1e-12).any():
        raise ValueError("Normal vectors must be finite and nonzero")

    return values / lengths


def angular_errors(actual, expected):
    dot = np.sum(unit_vectors(actual) * unit_vectors(expected), axis=-1)
    return np.degrees(np.arccos(np.clip(dot, -1, 1)))


def annotation_normals_at_locations(xy, xyz, locations, image_hw):
    """Rasterize annotation correspondence only inside this scoring diagnostic."""
    xyz = np.asarray(xyz, dtype=float)
    tangent_u = np.gradient(xyz, axis=1)
    tangent_v = np.gradient(xyz, axis=0)
    normal_grid = unit_vectors(np.cross(tangent_u, tangent_v))
    specification = GridSpec(*xy.shape[:2])
    mesh = Mesh(
        np.column_stack((xy.reshape(-1, 2), np.ones(specification.count))),
        specification.uv(),
        specification.triangles(),
    )
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), tuple(image_hw))
    rendered = rasterize(mesh, camera)
    points = np.rint(locations).astype(int)
    supported = rendered.valid[points[:, 1], points[:, 0]]
    uv = rendered.uv[points[:, 1], points[:, 0]].copy()
    uv[~supported] = 0
    map_x = (uv[:, 0:1] * (normal_grid.shape[1] - 1)).astype(np.float32)
    map_y = (uv[:, 1:2] * (normal_grid.shape[0] - 1)).astype(np.float32)
    samples = cv2.remap(normal_grid, map_x, map_y, cv2.INTER_LINEAR)[:, 0]
    return unit_vectors(samples), supported


def calibrated_holdout(colors, normals, train_mask):
    colors = np.asarray(colors, dtype=float)
    normals = unit_vectors(normals)
    train_mask = np.asarray(train_mask, dtype=bool)

    if colors.shape != normals.shape or train_mask.shape != (len(colors),):
        raise ValueError("Calibration arrays must describe the same patch samples")

    if not np.isfinite(colors).all():
        raise ValueError("Calibration colors must be finite")

    if train_mask.sum() < 8 or (~train_mask).sum() < 8:
        raise ValueError("Each spatial half needs at least eight supported samples")

    normal_design = np.column_stack((normals, np.ones(len(normals))))
    color_design = np.column_stack((colors, np.ones(len(colors))))
    forward, _, forward_rank, _ = np.linalg.lstsq(
        normal_design[train_mask], colors[train_mask], rcond=1e-6
    )
    inverse, _, inverse_rank, _ = np.linalg.lstsq(
        color_design[train_mask], normals[train_mask], rcond=1e-6
    )
    predicted_colors = normal_design[~train_mask] @ forward
    predicted_normals = color_design[~train_mask] @ inverse
    baseline_colors = colors[train_mask].mean(axis=0)
    baseline_normals = normals[train_mask].mean(axis=0)
    residual = predicted_colors - colors[~train_mask]
    baseline_residual = baseline_colors - colors[~train_mask]
    denominator = float(np.sum(baseline_residual**2))
    error = angular_errors(predicted_normals, normals[~train_mask])
    baseline_error = angular_errors(
        np.broadcast_to(baseline_normals, predicted_normals.shape), normals[~train_mask]
    )
    return {
        "training_patches": int(train_mask.sum()),
        "heldout_patches": int((~train_mask).sum()),
        "normal_to_rgb_design_rank": int(forward_rank),
        "rgb_to_normal_design_rank": int(inverse_rank),
        "heldout_rgb_rms_per_channel": float(np.sqrt(np.mean(residual**2))),
        "heldout_constant_rgb_rms_per_channel": float(
            np.sqrt(np.mean(baseline_residual**2))
        ),
        "heldout_rgb_r2_against_training_mean": (
            1 - float(np.sum(residual**2)) / denominator
            if denominator > 1e-16
            else None
        ),
        "normal_errors_degrees": error,
        "constant_normal_errors_degrees": baseline_error,
    }


def quantiles(values):
    values = np.asarray(values)
    return {
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def audit(screen_report, manifest, native_rgb_root, output):
    screen_path = Path(screen_report)
    previous = json.loads(screen_path.read_text())
    output = Path(output)

    if output.exists():
        raise FileExistsError("The normal calibration audit needs a fresh output")

    if file_hash(manifest) != previous["manifest_sha256"]:
        raise ValueError("The audit manifest differs from the frozen RGB screen")

    pages = RGBPages(manifest, "validation", seed=29)
    frozen_records = {record["id"]: record for record in previous["records"]}

    if len(frozen_records) != 126 or set(frozen_records) != {
        entry["id"] for entry in pages.entries
    }:
        raise ValueError("Exactly the frozen126 RGB observations are required")

    output.mkdir(parents=True)
    pooled = {}
    records = []
    started = time.perf_counter()

    with (output / "records.jsonl").open("x") as stream:
        for index, entry in enumerate(pages.entries):
            frozen = frozen_records[entry["id"]]
            observations = safe_path(screen_path.parent, frozen["observations"]["path"])

            if file_hash(observations) != frozen["observations"]["sha256"]:
                raise ValueError("Frozen RGB observations changed")

            with np.load(observations, allow_pickle=False) as arrays:
                locations = arrays["source_xy"].copy()
                recorded_colors = arrays["encoded_rgb"].copy()

            photo, _, xy, reference, composition = native_validation_composition(
                pages,
                index,
                native_rgb_root,
                isotropic_augmentation=True,
                return_reference=True,
            )

            if (
                hashlib.sha256(photo.tobytes()).hexdigest()
                != frozen["input_rgb_float_sha256"]
            ):
                raise ValueError("The native photo differs from the frozen RGB screen")

            if composition != frozen["composition"]:
                raise ValueError("Native composition provenance changed")

            radius = frozen["selection"]["settings"]["patch_radius"]
            replayed = patch_medians(photo, locations, radius)

            if not np.allclose(replayed, recorded_colors, atol=1e-7, rtol=0):
                raise ValueError("Selected colors do not replay from native pixels")

            normal, normal_support = annotation_normals_at_locations(
                xy, pages.samples[index]["xyz"], locations, photo.shape[:2]
            )
            illumination = patch_medians(
                reference["illumination_rgb"], locations, radius
            )
            support = reference["support"]
            patch_support = np.asarray(
                [
                    support[
                        y - radius : y + radius + 1, x - radius : x + radius + 1
                    ].all()
                    for x, y in np.rint(locations).astype(int)
                ]
            )
            usable = normal_support & patch_support
            train_partition = (locations[:, 0] // 80 + locations[:, 1] // 80) % 2 == 0
            record = {
                "id": entry["id"],
                "selected_patches": len(locations),
                "supported_patches": int(usable.sum()),
                "unsupported_patches": int((~usable).sum()),
                "calibrations": {},
            }

            for name, samples in (
                ("observed", replayed),
                ("blank_divisor", illumination),
            ):
                for encoding in ("encoded", "srgb_inverse"):
                    key = f"{name}/{encoding}"
                    valid = usable.copy()

                    if encoding == "srgb_inverse":
                        valid &= ((samples >= 0) & (samples <= 1)).all(axis=-1)
                        selected_colors = srgb_to_linear(samples[valid])
                    else:
                        selected_colors = samples[valid]

                    try:
                        measured = calibrated_holdout(
                            selected_colors, normal[valid], train_partition[valid]
                        )
                    except ValueError as error:
                        record["calibrations"][key] = {
                            "status": "insufficient_or_degenerate",
                            "reason": str(error),
                        }
                        continue

                    errors = measured.pop("normal_errors_degrees")
                    baseline_errors = measured.pop("constant_normal_errors_degrees")
                    measured.update(
                        status="measured",
                        normal_error_degrees=quantiles(errors),
                        constant_normal_error_degrees=quantiles(baseline_errors),
                        excluded_selected_patches=int((~valid).sum()),
                    )
                    pooled.setdefault(key, {"errors": [], "baseline": []})
                    pooled[key]["errors"].extend(errors.tolist())
                    pooled[key]["baseline"].extend(baseline_errors.tolist())
                    record["calibrations"][key] = measured

            records.append(record)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()

    summary = {
        "captures": len(records),
        "selected_patches": sum(record["selected_patches"] for record in records),
        "unsupported_patches": sum(record["unsupported_patches"] for record in records),
        "calibrations": {},
    }

    for key, values in pooled.items():
        measured = [
            record["calibrations"][key]
            for record in records
            if record["calibrations"][key]["status"] == "measured"
        ]
        summary["calibrations"][key] = {
            "measured_captures": len(measured),
            "unmeasured_captures": 126 - len(measured),
            "heldout_patch_count": len(values["errors"]),
            "normal_error_degrees_pooled": quantiles(values["errors"]),
            "constant_normal_error_degrees_pooled": quantiles(values["baseline"]),
            "heldout_rgb_rms_per_channel_by_capture": quantiles(
                [row["heldout_rgb_rms_per_channel"] for row in measured]
            ),
        }

    report = {
        "schema": "oneshotscan-chromatic-normal-calibration-audit-v1",
        "scope": "annotation-assisted per-capture calibration; spatial checkerboard holdout",
        "qualifies_scanner_accuracy": False,
        "annotation_role": "normals and per-capture fitted color/normal transforms; unavailable at inference",
        "reference_role": "blank-divisor arm only; absent from original RGB selection",
        "reference_is_identified_physical_lighting": False,
        "normal_coordinate_frame": "the annotation XYZ frame; angular errors in degrees",
        "split": "80-native-pixel spatial checkerboard; within-capture holdout",
        "screen_report_sha256": file_hash(screen_path),
        "manifest_sha256": file_hash(manifest),
        "audit_source_sha256": file_hash(__file__),
        "summary": summary,
        "records": records,
        "wall_seconds": time.perf_counter() - started,
        "limitations": [
            "No unknown-light calibration or depth recovery is performed.",
            "The affine per-capture fit uses annotation normals and is only a cue diagnostic.",
            "A successful within-capture fit does not imply RGB-only recoverability.",
            "Finite annotation derivatives and interpolated normals approximate creases.",
            "sRGB inverse transfer assumes an unknown camera response; no physical albedo reference exists.",
        ],
    }

    with (output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print("SUMMARY", json.dumps(summary), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-report", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
