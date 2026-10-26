"""Validation-only degradation checks for pixel-decoded UV references."""

from collections import defaultdict
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from oneshotscan.markers.coded_reference import (
    CODE_CENTERS_RC,
    QUIET_HALF_SIZE,
    detect_coded_references,
)
from oneshotscan.data.io import load_sample, read_manifest, read_rgb, write_json
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.framing import framing_receipt, predict_marker_image
from oneshotscan.markers.model import load_checkpoint
from oneshotscan.markers.quality import refine_uv_prediction
from oneshotscan.markers.train import validate_checkpoint_split


CONDITIONS = ("blur-gain", "two-codes", "one-code", "no-codes", "blank")


def erase_reference_ids(image, anchors, identifiers):
    """Remove decoded code regions without consulting annotation coordinates."""
    result = np.asarray(image, dtype=np.float32).copy()
    erased = np.zeros(result.shape[:2], dtype=np.uint8)

    for anchor in anchors:
        if anchor.identifier not in identifiers:
            continue

        row, column = CODE_CENTERS_RC[anchor.identifier]
        radius = QUIET_HALF_SIZE + 0.3
        corners = np.array(
            [
                [-radius, -radius],
                [radius, -radius],
                [radius, radius],
                [-radius, radius],
            ],
            dtype=np.float32,
        ) + [column, row]
        projected = cv2.perspectiveTransform(
            corners[None].astype(np.float32), anchor.homography()
        )[0]
        cv2.fillConvexPoly(erased, np.rint(projected).astype(np.int32), 1)

    result[erased > 0] = [0.01, 0.02, 0.1]
    return result, erased.astype(bool)


def degrade_marker_image(image, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown marker robustness condition")

    if condition == "blur-gain":
        return np.clip(cv2.GaussianBlur(image, (0, 0), 0.8) * 0.75 + 0.03, 0, 1)

    if condition == "blank":
        result = np.empty_like(image)
        result[:] = [0.01, 0.02, 0.1]
        return result

    anchors = detect_coded_references(image)
    remove = {
        "two-codes": {1, 3},
        "one-code": {1, 2, 3},
        "no-codes": {0, 1, 2, 3},
    }[condition]
    return erase_reference_ids(image, anchors, remove)[0]


def evaluate_uv_robustness(
    checkpoint_path: str | Path,
    tflite_path: str | Path,
    manifest_path: str | Path,
    marker_directory: str | Path,
    output_path: str | Path,
    *,
    capture_count: int = 24,
    constrain_references: bool = False,
    centroid_mode: str = "peaks",
    direction_mode: str = "neural",
    input_frame: str = "native",
) -> dict:
    """Measure actual INT8 inference after controlled validation-only degradations.

    Single-code, no-code and blank exposures must not acquire a verified origin.
    Positive degradations are diagnostics, with missing markers counted as misses.
    No parameters or model weights are fitted by this evaluation.
    """
    from oneshotscan.markers.export import TFLiteRunner

    if centroid_mode not in {"peaks", "components"}:
        raise ValueError("Centroid mode must be peaks or components")

    if direction_mode not in {"neural", "macro-tps"}:
        raise ValueError("Direction mode must be neural or macro-tps")

    if direction_mode == "macro-tps" and centroid_mode != "components":
        raise ValueError("Macro TPS directions require component centroids")

    frame_receipt = framing_receipt(input_frame)
    manifest = Path(manifest_path)
    entries = [
        entry for entry in read_manifest(manifest) if entry["split"] == "validation"
    ]
    output = Path(output_path)

    if (
        not entries
        or any(entry["source_dataset"] != "uvdoc-raw" for entry in entries)
        or not 1 <= capture_count <= 126
    ):
        raise ValueError("Robustness evaluation requires bounded UVDoc validation data")

    if output.exists():
        raise FileExistsError(
            "Robustness evidence must not overwrite an existing report"
        )

    model, metadata = load_checkpoint(checkpoint_path)
    validate_checkpoint_split(metadata, entries, "validation")
    torch.set_num_threads(2)
    runner = TFLiteRunner(tflite_path)
    chosen = np.linspace(
        0, len(entries) - 1, min(capture_count, len(entries)), dtype=int
    )
    records = []
    pooled = defaultdict(list)

    for index in chosen:
        entry = entries[index]
        sample = load_sample(manifest.parent / entry["path"])
        marker = read_rgb(
            Path(marker_directory) / "samples/uv" / (entry["id"] + ".png")
        )
        rows = np.asarray(sample.metadata["selected_rows"])
        columns = np.asarray(sample.metadata["selected_cols"])
        region = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]

        for condition in CONDITIONS:
            degraded = degrade_marker_image(marker, condition)
            prediction = predict_marker_image(
                lambda pixels: runner.predict(pixels, model.config),
                degraded,
                input_frame=input_frame,
                topology_output=model.config.topology_output,
            )
            record = {"id": entry["id"], "condition": condition, "verified": False}

            try:
                graph, _, _ = refine_uv_prediction(
                    degraded,
                    prediction,
                    sample.spec,
                    rows,
                    columns,
                    prediction_hw=degraded.shape[:2],
                    orientation_verified=True,
                    reference_mode="coded",
                    constrain_references=constrain_references,
                    centroid_mode=centroid_mode,
                    direction_mode=direction_mode,
                )
                dense = resize_points(graph.dense_xy, degraded.shape[:2], (512, 512))
                measured = np.isfinite(dense[region]).all(axis=-1)
                measured &= graph.dense_confidence[region] >= 0.05
                measured &= graph.dense_reference_verified[region]
                record.update(
                    verified=bool(measured.any()),
                    decoded_ids=graph.diagnostics["coded_reference_ids"],
                    measured_nodes=int(measured.sum()),
                )
            except ValueError as error:
                region_shape = (rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1)
                measured = np.zeros(region_shape, dtype=bool)
                record.update(reason=str(error), measured_nodes=0, decoded_ids=[])
                dense = None

            # Ground truth is read only after inference and reference verification.
            with np.load(
                manifest.parent / "dense_annotations" / (entry["id"] + ".npz"),
                allow_pickle=False,
            ) as arrays:
                truth = arrays["xy"]

            if measured.any():
                expected = truth[region]
                errors = np.linalg.norm(
                    dense[region][measured] - expected[measured], axis=-1
                )
                row, column = np.meshgrid(
                    np.arange(rows[0], rows[-1] + 1),
                    np.arange(columns[0], columns[-1] + 1),
                    indexing="ij",
                )
                nominal = (row - 1) * 59 + column - 1
                nearest = cKDTree(truth[1:-1, 1:-1].reshape(-1, 2)).query(
                    dense[region][measured]
                )[1]
                wrong = int((nearest != nominal[measured]).sum())
                pooled[condition].extend(errors.tolist())
                record.update(correct_1px=int((errors <= 1).sum()), wrong_indices=wrong)
            else:
                record.update(correct_1px=0, wrong_indices=0)

            record["reference_nodes"] = int(measured.size)
            records.append(record)

        print(f"Robustness capture {entry['id']} complete", flush=True)

    summary = {}

    for condition in CONDITIONS:
        selected = [record for record in records if record["condition"] == condition]
        measured = sum(record["measured_nodes"] for record in selected)
        total = sum(record["reference_nodes"] for record in selected)
        errors = pooled[condition]
        summary[condition] = {
            "captures": len(selected),
            "verified_captures": sum(record["verified"] for record in selected),
            "referenced_nodes": measured,
            "coverage": measured / total,
            "all_node_recall_1px": sum(record["correct_1px"] for record in selected)
            / total,
            "wrong_index_rate_among_referenced": (
                sum(record["wrong_indices"] for record in selected) / measured
                if measured
                else None
            ),
            "matched_p95_px": float(np.quantile(errors, 0.95)) if errors else None,
        }

    negative_pass = all(
        summary[condition]["referenced_nodes"] == 0
        for condition in ("one-code", "no-codes", "blank")
    )
    report = {
        "split": "validation",
        "constrain_references": constrain_references,
        "centroid_mode": centroid_mode,
        "direction_mode": direction_mode,
        "input_framing": frame_receipt,
        "direction_source_sha256": (
            hashlib.sha256(
                Path(__file__).with_name("macro_directions.py").read_bytes()
            ).hexdigest()
            if direction_mode == "macro-tps"
            else None
        ),
        "checkpoint_sha256": hashlib.sha256(
            Path(checkpoint_path).read_bytes()
        ).hexdigest(),
        "tflite_sha256": hashlib.sha256(Path(tflite_path).read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selected_ids": [entries[index]["id"] for index in chosen],
        "negative_reference_checks": "pass" if negative_pass else "fail",
        "positive_conditions": "diagnostics; no fitting or selection from test data",
        "summary": summary,
        "per_capture": records,
    }
    write_json(output, report)
    return report
