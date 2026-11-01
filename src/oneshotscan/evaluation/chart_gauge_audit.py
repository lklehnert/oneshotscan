"""Measure discrete chart-gauge changes without changing scanner scores."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr

from oneshotscan.data.rgb_data import file_hash, load_rgb_manifest, safe_path
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)


def corners(xy):
    xy = np.asarray(xy, dtype=float)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 2
        or not np.isfinite(xy).all()
    ):
        raise ValueError("A finite full-page XY chart is required")

    return xy[[0, 0, -1, -1], [0, -1, -1, 0]]


def origin(xy):
    return int(np.argmin(corners(xy).sum(axis=-1)))


def rotate_source(xy, radians):
    cosine, sine = np.cos(radians), np.sin(radians)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return np.asarray(xy) @ rotation.T


def nearest_switch_degrees(xy):
    """Find the nearest active corner-score crossing under source rotation."""
    points = corners(xy)
    candidates = []

    for first in range(4):
        for second in range(first):
            dx, dy = points[first] - points[second]

            if np.hypot(dx, dy) < 1e-10:
                raise ValueError("Distinct page corners are required")

            base = np.arctan2(-(dx + dy), dx - dy)

            for turn in range(-2, 3):
                angle = base + turn * np.pi

                if not -np.pi <= angle <= np.pi:
                    continue

                before = origin(rotate_source(xy, angle - 1e-7))
                after = origin(rotate_source(xy, angle + 1e-7))

                if before != after:
                    candidates.append(abs(angle))

    if not candidates:
        raise ValueError("No active canonical-corner crossing was found")

    return float(np.degrees(min(candidates)))


def canonical_samples(xy, grid_hw=(33, 25)):
    canonical = np.rot90(xy, origin(xy))
    return sample_grid(canonical, unit_lattice(grid_hw))


def rotation_label_jump(xy, degrees):
    """Undo the source rotation but retain each target's chosen chart gauge."""
    radians = np.radians(degrees)
    before = canonical_samples(xy)
    after = canonical_samples(rotate_source(xy, radians))
    restored = rotate_source(after, -radians)
    return np.linalg.norm(before - restored, axis=-1).ravel()


def restore_native_xy(xy, cache_hw, native_hw):
    scale = np.asarray(native_hw[::-1]) / np.asarray(cache_hw[::-1])
    return (np.asarray(xy) + 0.5) * scale - 0.5


def native_protocol_xy(xy, native_hw, index):
    """Mirror the fixed native protocol's geometry-only pose, without RGB."""
    rng = np.random.default_rng(10000 + index)
    turns = int(rng.integers(4))
    height, width = native_hw
    points = np.asarray(xy).copy()

    for _ in range(turns):
        points = np.stack((points[..., 1], width - 1 - points[..., 0]), axis=-1)
        height, width = width, height

    scale_x, _ = rng.uniform(0.65, 1.02, 2)
    dimensions = np.array([width, height])
    points = points * scale_x + (dimensions - 1) * (1 - scale_x) / 2
    return points, (height, width)


def inspect_chart(xy, cache_hw, native_hw):
    native = restore_native_xy(xy, cache_hw, native_hw)
    margins = []
    frame_disagreements = []

    for turn in range(4):
        angle = turn * np.pi / 2
        camera_chart = rotate_source(native, angle)
        square_chart = rotate_source(xy, angle)
        margins.append(nearest_switch_degrees(camera_chart))
        frame_disagreements.append(origin(camera_chart) != origin(square_chart))

    return {
        "native_switch_distance_degrees_by_quarter_turn": margins,
        "native_square_origin_disagreement_by_quarter_turn": frame_disagreements,
    }


def correlated_errors(records, report_path):
    report = json.loads(Path(report_path).read_text())
    by_id = {record["id"]: record for record in records}
    samples = report["per_sample"]

    if len(samples) != 126 or set(by_id) != {row["id"] for row in samples}:
        raise ValueError("Correlation requires the identical full native126 split")

    margin = [by_id[row["id"]]["protocol_switch_distance_degrees"] for row in samples]
    median = [row["map_error_source_px"]["median"] for row in samples]
    tail = [row["map_error_source_px"]["p95"] for row in samples]
    return {
        "report": str(report_path),
        "report_sha256": file_hash(report_path),
        "margin_vs_capture_median_spearman": float(spearmanr(margin, median).statistic),
        "margin_vs_capture_p95_spearman": float(spearmanr(margin, tail).statistic),
        "causal_explanation_established": False,
    }


def audit(manifest, output, reports=()):
    manifest, output = Path(manifest).resolve(), Path(output)

    if output.exists():
        raise FileExistsError("The gauge audit requires a fresh output path")

    payload = load_rgb_manifest(manifest)
    cache_hw = tuple(payload["input_hw"])
    grouped = defaultdict(list)
    records = []
    validation_index = 0
    started = time.monotonic()

    for entry in payload["samples"]:
        path = safe_path(manifest.parent, entry["path"])

        if file_hash(path) != entry["sha256"]:
            raise ValueError("A prepared annotation archive changed")

        with np.load(path, allow_pickle=False) as arrays:
            xy = arrays["xy"].copy()

        native_hw = tuple(entry["native_rgb_hw"])
        record = {
            "id": entry["id"],
            "split": entry["split"],
            "source_dataset": entry["source_dataset"],
            "prepared_sample_sha256": entry["sha256"],
            **inspect_chart(xy, cache_hw, native_hw),
        }

        if entry["split"] == "validation":
            native = restore_native_xy(xy, cache_hw, native_hw)
            protocol_xy, protocol_hw = native_protocol_xy(
                native, native_hw, validation_index
            )
            record["protocol_hw"] = list(protocol_hw)
            record["protocol_switch_distance_degrees"] = nearest_switch_degrees(
                protocol_xy
            )
            record["protocol_origin"] = origin(protocol_xy)
            record["protocol_rotation_jump_source_px"] = {
                str(degrees): distribution(rotation_label_jump(protocol_xy, degrees))
                for degrees in (-5, -1, 1, 5)
            }
            validation_index += 1

        records.append(record)
        grouped[(entry["source_dataset"], entry["split"])].append(record)

    summaries = {}

    for (source, split), rows in grouped.items():
        margins = np.array(
            [row["native_switch_distance_degrees_by_quarter_turn"] for row in rows]
        )
        disagreements = np.array(
            [row["native_square_origin_disagreement_by_quarter_turn"] for row in rows]
        )
        summaries[f"{source}/{split}"] = {
            "captures": len(rows),
            "capture_quarter_turn_states": int(margins.size),
            "switch_distance_degrees": distribution(margins.ravel()),
            "states_with_switch_within_degrees": {
                str(limit): int((margins <= limit).sum()) for limit in (1, 5, 10)
            },
            "native_square_origin_disagreements": int(disagreements.sum()),
        }

    validation = [row for row in records if row["split"] == "validation"]
    result = {
        "schema": "oneshotscan-chart-gauge-audit-v1",
        "scope": "annotation and existing-report diagnostic; no new scanner inference",
        "qualifies_scanner_accuracy": False,
        "manifest": str(manifest),
        "manifest_sha256": file_hash(manifest),
        "source_sha256": file_hash(__file__),
        "captures": len(records),
        "summaries": summaries,
        "fixed_native126": {
            "captures": len(validation),
            "switch_distance_degrees": distribution(
                [row["protocol_switch_distance_degrees"] for row in validation]
            ),
            "captures_with_switch_within_degrees": {
                str(limit): sum(
                    row["protocol_switch_distance_degrees"] <= limit
                    for row in validation
                )
                for limit in (1, 5, 10)
            },
            "existing_report_correlations": [
                correlated_errors(validation, report) for report in reports
            ],
        },
        "per_sample": records,
        "wall_seconds": time.monotonic() - started,
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print(json.dumps({key: result[key] for key in ("summaries", "fixed_native126")}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", action="append", default=[])
    arguments = parser.parse_args()
    audit(arguments.manifest, arguments.output, arguments.report)


if __name__ == "__main__":
    main()
