"""Paired native-input float/INT8 audits with separate detector and hybrid gates."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import load_sample, read_manifest, read_rgb, write_json
from oneshotscan.markers.uv_evaluation import _cached_graph
from oneshotscan.markers.uv_pipeline import restore_uv_material


RAW_LIMITS = {
    "coordinate_p95_px": 1.0,
    "coordinate_max_px": 8.0,
    "confidence_mae": 0.03,
    "acceptance_change_rate": 0.01,
}
HYBRID_DRIFT_LIMITS = {
    "map_p95_drift_native_px": 1.0,
    "map_max_drift_native_px": 8.0,
    "capture_acceptance_change_rate": 0.01,
    "map_valid_mask_change_rate": 0.01,
}
RESEARCH_TARGETS = {
    "accepted_capture_fraction_min": 0.95,
    "all_reference_map_recall_1px_min": 0.95,
    "matched_pooled_map_p95_px_max": 0.5,
    "referenced_assigned_marker_index_error_rate_max": 0.002,
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_drift(errors):
    values = np.asarray(errors, dtype=float).reshape(-1)

    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Drift values must be finite nonnegative distances")

    return {
        "count": int(values.size),
        "median_px": float(np.median(values)) if values.size else None,
        "p95_px": float(np.quantile(values, 0.95)) if values.size else None,
        "p99_px": float(np.quantile(values, 0.99)) if values.size else None,
        "max_px": float(values.max()) if values.size else None,
    }


def upper_limit_gate(measured, limits):
    checks = {
        key: (
            measured.get(key) is not None
            and np.isfinite(measured[key])
            and measured[key] <= limit
        )
        for key, limit in limits.items()
    }
    return {
        "result": "pass" if all(checks.values()) else "fail",
        "checks": {key: bool(value) for key, value in checks.items()},
        "limits": limits,
    }


def _paired_evidence(first, second, entries, manifest_hash, split):
    for evidence in (first, second):
        summary = evidence["summary"]

        if (
            summary["manifest_sha256"] != manifest_hash
            or summary["split"] != split
            or summary["pixels_at_resolution"] != 512
            or summary["inference_input"] != "native"
            or {record["id"] for record in evidence["per_sample"]}
            != {entry["id"] for entry in entries}
        ):
            raise ValueError("Paired evidence must match the native-input split")

    for key in (
        "model_checkpoint_sha256",
        "decoder_source_sha256",
        "reference_decoder_source_sha256",
        "reference_mode",
        "constrain_references",
    ):
        if first["summary"][key] != second["summary"][key]:
            raise ValueError(
                "Paired evidence has different model or decoder provenance"
            )

    if first["summary"].get("centroid_mode", "peaks") != second["summary"].get(
        "centroid_mode", "peaks"
    ):
        raise ValueError("Paired evidence has different centroid decoder profiles")

    if first["summary"].get("direction_mode", "neural") != second["summary"].get(
        "direction_mode", "neural"
    ):
        raise ValueError("Paired evidence has different direction decoder profiles")

    if first["summary"].get("direction_mode", "neural") == "macro-tps":
        source_hashes = [
            item["summary"].get("direction_source_sha256") for item in (first, second)
        ]

        if not source_hashes[0] or source_hashes[0] != source_hashes[1]:
            raise ValueError("Paired macro direction source hashes must match")

    if first["summary"].get("input_framing") != second["summary"].get("input_framing"):
        raise ValueError("Paired evidence has different input framing provenance")

    first_hashes = {
        record["id"]: record["native_marker_sha256"] for record in first["per_sample"]
    }
    second_hashes = {
        record["id"]: record["native_marker_sha256"] for record in second["per_sample"]
    }

    if first_hashes != second_hashes:
        raise ValueError("Paired inference must consume identical native marker pixels")

    if (
        first["summary"]["integer_artifact_sha256"] is not None
        or second["summary"]["integer_artifact_sha256"] is None
    ):
        raise ValueError("Expected float evidence followed by integer evidence")


def evaluate_uv_pair(
    manifest_path,
    raw_directory,
    float_predictions,
    integer_predictions,
    output_path,
    *,
    split="validation",
    allow_test=False,
    output_hw=(321, 217),
):
    """Compare cached predictions using the historical interior-map protocol.

    Missing or unverified outputs are reported as mask/capture changes, rather
    than silently disappearing from conditional coordinate-drift distributions.
    Calibration scores describe the unchanged checkpoint at a 3-pixel tolerance.
    """
    if split not in {"validation", "test"} or (split == "test" and not allow_test):
        raise ValueError("Paired development evaluation defaults to validation")

    manifest = Path(manifest_path)
    output = Path(output_path)
    entries = [entry for entry in read_manifest(manifest) if entry["split"] == split]
    allowed = {"uvdoc-raw"}

    if split == "test":
        allowed.add("uvdoc-benchmark")

    if not entries or any(entry["source_dataset"] not in allowed for entry in entries):
        raise ValueError("Paired evaluation requires UVDoc marker-channel data")

    if output.exists():
        raise FileExistsError("Paired evidence must not overwrite an existing report")

    directories = [Path(float_predictions), Path(integer_predictions)]
    evidence = [json.loads((path / "metrics.json").read_text()) for path in directories]
    _paired_evidence(*evidence, entries, _sha256(manifest), split)
    pooled = defaultdict(list)
    records = []
    map_pixels = int(np.prod(output_hw)) * len(entries)
    changed_map_pixels = 0
    coarse_nodes = 0
    changed_coarse_nodes = 0
    changed_raw_acceptance = 0

    for entry in entries:
        identifier = entry["id"]
        sample = load_sample(manifest.parent / entry["path"])
        source_path = Path(raw_directory) / "samples/rgb" / (identifier + ".png")
        source = read_rgb(source_path)

        if (
            sample.metadata["geometry_id"] != entry["geometry_id"]
            or sample.metadata["source_dataset"] != entry["source_dataset"]
            or source.shape[:2] != tuple(sample.metadata["source_image_hw"])
        ):
            raise ValueError("Source or sample provenance disagrees with the profile")

        arrays = []

        for directory in directories:
            with np.load(
                directory / (identifier + ".npz"), allow_pickle=False
            ) as cache:
                arrays.append({key: cache[key].copy() for key in cache.files})

        for values in arrays:
            if (
                values["raw_xy"].shape != sample.xy.shape
                or values["raw_confidence"].shape != sample.visible.shape
                or not np.isfinite(values["raw_xy"]).all()
                or not np.isfinite(values["raw_confidence"]).all()
                or np.any(
                    (values["raw_confidence"] < 0) | (values["raw_confidence"] > 1)
                )
            ):
                raise ValueError("Invalid raw prediction cache")

        raw_error = np.linalg.norm(arrays[0]["raw_xy"] - arrays[1]["raw_xy"], axis=-1)
        pooled["raw_drift"].extend(raw_error.tolist())
        pooled["confidence_error"].extend(
            np.abs(arrays[0]["raw_confidence"] - arrays[1]["raw_confidence"]).tolist()
        )
        raw_acceptance = [values["raw_confidence"] >= 0.5 for values in arrays]
        changed_raw_acceptance += int((raw_acceptance[0] != raw_acceptance[1]).sum())
        accepted_union = raw_acceptance[0] | raw_acceptance[1]
        pooled["raw_accepted_union_drift"].extend(raw_error[accepted_union].tolist())

        for name, values in zip(("float", "int8"), arrays, strict=True):
            correct = sample.visible & (
                np.linalg.norm(values["raw_xy"] - sample.xy, axis=-1) <= 3.0
            )
            pooled[name + "_brier"].extend(
                ((values["raw_confidence"] - correct.astype(float)) ** 2).tolist()
            )

        coarse_masks = [
            values["coarse_reference_verified"]
            & np.isfinite(values["xy"]).all(axis=-1)
            & (values["confidence"] >= 0.05)
            for values in arrays
        ]
        coarse_nodes += coarse_masks[0].size
        changed_coarse_nodes += int((coarse_masks[0] != coarse_masks[1]).sum())
        restored = []
        failures = []

        for values in arrays:
            try:
                result = restore_uv_material(
                    source,
                    _cached_graph(values, source.shape[:2]),
                    np.asarray(sample.metadata["selected_rows"]),
                    np.asarray(sample.metadata["selected_cols"]),
                    output_hw,
                    marker_hw=source.shape[:2],
                    extent="interior",
                )
                restored.append(result)
                failures.append(None)
            except ValueError as error:
                restored.append(None)
                failures.append(str(error))

        masks = [
            result.result.valid if result is not None else np.zeros(output_hw, bool)
            for result in restored
        ]
        changed_map_pixels += int((masks[0] != masks[1]).sum())
        comparable = masks[0] & masks[1]
        map_drift = np.empty(0)

        if comparable.any():
            delta = restored[0].backward.xy - restored[1].backward.xy
            map_drift = np.linalg.norm(delta[comparable], axis=-1)
            pooled["map_drift"].extend(map_drift.tolist())

        records.append(
            {
                "id": identifier,
                "source_rgb_sha256": _sha256(source_path),
                "prediction_cache_sha256": [
                    _sha256(directory / (identifier + ".npz"))
                    for directory in directories
                ],
                "float_accepted": restored[0] is not None,
                "int8_accepted": restored[1] is not None,
                "float_rejection": failures[0],
                "int8_rejection": failures[1],
                "raw_drift_512px": summarize_drift(raw_error),
                "map_drift_native_source_px": summarize_drift(map_drift),
                "map_compared_pixels": int(comparable.sum()),
                "map_changed_valid_pixels": int((masks[0] != masks[1]).sum()),
            }
        )

    raw = summarize_drift(pooled["raw_drift"])
    raw_measured = {
        "coordinate_p95_px": raw["p95_px"],
        "coordinate_max_px": raw["max_px"],
        "confidence_mae": float(np.mean(pooled["confidence_error"])),
        "acceptance_change_rate": changed_raw_acceptance / coarse_nodes,
    }
    map_drift = summarize_drift(pooled["map_drift"])
    hybrid_measured = {
        "map_p95_drift_native_px": map_drift["p95_px"],
        "map_max_drift_native_px": map_drift["max_px"],
        "capture_acceptance_change_rate": sum(
            record["float_accepted"] != record["int8_accepted"] for record in records
        )
        / len(records),
        "map_valid_mask_change_rate": changed_map_pixels / map_pixels,
    }
    report = {
        "split": split,
        "captures": len(entries),
        "manifest_sha256": _sha256(manifest),
        "evidence_sha256": [_sha256(path / "metrics.json") for path in directories],
        "evaluator_source_sha256": _sha256(__file__),
        "raw_detector": {
            **raw_measured,
            "drift_512px": raw,
            "accepted_union_drift_512px": summarize_drift(
                pooled["raw_accepted_union_drift"]
            ),
            "float_brier_at_3px": float(np.mean(pooled["float_brier"])),
            "int8_brier_at_3px": float(np.mean(pooled["int8_brier"])),
            "unchanged_release_gate": upper_limit_gate(raw_measured, RAW_LIMITS),
        },
        "hybrid_system": {
            **hybrid_measured,
            "map_drift_native_source_px": map_drift,
            "referenced_coarse_mask_change_rate": changed_coarse_nodes / coarse_nodes,
            "float_accepted_captures": sum(r["float_accepted"] for r in records),
            "int8_accepted_captures": sum(r["int8_accepted"] for r in records),
            "independent_system_drift_gate": upper_limit_gate(
                hybrid_measured, HYBRID_DRIFT_LIMITS
            ),
            "not_standalone_detector_qualification": True,
        },
        "direction_mode": evidence[0]["summary"].get("direction_mode", "neural"),
        "input_framing": evidence[0]["summary"].get("input_framing"),
        "direction_source_sha256": evidence[0]["summary"].get(
            "direction_source_sha256"
        ),
        "calibration_scope": "unchanged validation-sample fit; native inputs only scored",
        "map_drift_scope": "jointly accepted and valid pixels; mask changes also reported",
        "extent": "interior",
        "output_hw": list(output_hw),
        "per_capture": records,
    }
    write_json(output, report)
    return report
