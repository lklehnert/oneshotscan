"""Compare complete native evaluations from their original per-point errors."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from oneshotscan.evaluation.geometry_recovery import (
    ERROR_LENGTHS,
    SCHEMA,
    validate_errors,
)
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    NORMALIZED_REJECTION_ERROR,
    distribution,
)


PROTOCOL_KEYS = (
    "schema",
    "manifest_sha256",
    "input_contract",
    "ground_truth_in_scanner_inputs",
    "camera_intrinsics_supplied",
    "manual_page_dimensions_supplied",
    "composition_frame",
    "isotropic_augmentation",
    "metric_grid_hw",
    "source_metric_frame",
    "normalized_metric_frame",
    "selected_ids",
    "complete_validation_split",
    "exact_capture_recovery",
    "illumination_applied_before_geometry_scoring",
)
SUMMARY_KEYS = {
    "grid_source": "grid_error_source_px_all_captures",
    "grid_normalized": "grid_error_320eq_px_all_captures",
    "dense_source": "map_error_source_px_all_captures",
    "dense_normalized": "map_error_320eq_px_all_captures",
}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def protocol_digest(protocol):
    encoded = json.dumps(protocol, sort_keys=True, allow_nan=False).encode()
    return digest(encoded)


def load_complete_trial(report_path):
    """Verify all 126 journals against their completed report and protocol."""
    report_path = Path(report_path)
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    protocol = report["protocol"]
    identifiers = protocol["selected_ids"]

    if (
        protocol["schema"] != "oneshotscan-rgb-scanner-native-evaluation-v1"
        or len(identifiers) != 126
        or len(set(identifiers)) != 126
        or report["captures"] != 126
        or protocol["complete_validation_split"] is not True
        or protocol["exact_capture_recovery"] is not True
        or protocol["metric_grid_hw"] != list(METRIC_HW)
        or protocol["composition_frame"] != "native-capture"
        or protocol["isotropic_augmentation"] is not True
        or protocol["source_metric_frame"] != "actual input-photo pixels"
        or protocol["normalized_metric_frame"]
        != "input x and y each scaled to a 320-pixel extent"
        or protocol["input_contract"] != ["ordinary unmarked RGB photograph"]
        or protocol["ground_truth_in_scanner_inputs"] is not False
        or protocol["camera_intrinsics_supplied"] is not False
        or protocol["manual_page_dimensions_supplied"] is not False
        or protocol["illumination_applied_before_geometry_scoring"] is not False
    ):
        raise ValueError("Comparison requires complete native RGB-only protocols")

    saved_protocol = json.loads((report_path.parent / "protocol.json").read_text())

    if saved_protocol != protocol:
        raise ValueError("Saved protocol differs from the completed report")

    records = report["per_sample"]

    if [record["id"] for record in records] != identifiers:
        raise ValueError("Report records must retain the protocol capture order")

    arrays = {name: [] for name in ERROR_LENGTHS}
    identities = []
    cache_hashes = []

    for position, record in enumerate(records):
        path = report_path.parent / "capture-errors" / f"{position:05d}.npz"
        payload = path.read_bytes()

        with np.load(BytesIO(payload), allow_pickle=False) as saved:
            if set(saved.files) != set(ERROR_LENGTHS) | {"envelope"}:
                raise ValueError("Capture cache has unexpected fields")

            envelope = json.loads(str(saved["envelope"].item()))
            errors = {name: saved[name].copy() for name in ERROR_LENGTHS}

        validate_errors(errors)
        identity = envelope["identity"]

        if (
            envelope["schema"] != SCHEMA
            or envelope["protocol_sha256"] != protocol_digest(protocol)
            or envelope["record"] != record
            or identity["id"] != record["id"]
            or identity["composition"] != record["composition"]
        ):
            raise ValueError("Capture cache differs from the report or protocol")

        for name in ("image_sha256", "annotation_xy_sha256", "annotation_xyz_sha256"):
            value = identity.get(name)

            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError("Capture identity requires array fingerprints")

        source_hw = record["input_hw"]

        if len(source_hw) != 2 or any(
            type(size) is not int or size <= 0 for size in source_hw
        ):
            raise ValueError("Capture requires positive native image dimensions")

        if record["status"] not in {"ok", "rejected"}:
            raise ValueError("Every capture needs an explicit scanner outcome")

        if record["status"] == "rejected":
            diagonal = float(np.hypot(*record["input_hw"]))

            for name, values in errors.items():
                penalty = (
                    diagonal if name.endswith("source") else NORMALIZED_REJECTION_ERROR
                )

                if not np.equal(values, penalty).all():
                    raise ValueError("Rejected capture penalties were changed")

        elif record["source_pixel_replay_exact"] is not True:
            raise ValueError("Accepted captures require exact source-pixel replay")

        for name, values in errors.items():
            if record["status"] == "ok":
                key = SUMMARY_KEYS[name].removesuffix("_all_captures")
                measured = distribution(values)

                if any(
                    not np.isclose(
                        measured[quantile],
                        record[key][quantile],
                        rtol=1e-12,
                        atol=1e-12,
                    )
                    for quantile in measured
                ):
                    raise ValueError("Capture quantiles differ from saved point errors")

            arrays[name].append(values)

        identities.append(identity)
        cache_hashes.append({"id": record["id"], "sha256": digest(payload)})

    pooled = {name: np.concatenate(values) for name, values in arrays.items()}

    for name, values in pooled.items():
        measured = distribution(values)
        recorded = report[SUMMARY_KEYS[name]]

        if any(
            not np.isclose(measured[key], recorded[key], rtol=1e-12, atol=1e-12)
            for key in measured
        ):
            raise ValueError("Report quantiles differ from pooled capture errors")

    accepted = sum(record["status"] == "ok" for record in records)

    if report["accepted"] != accepted or report["rejected"] != 126 - accepted:
        raise ValueError("Report acceptance counts differ from capture outcomes")

    return {
        "report": report,
        "report_path": str(report_path),
        "report_sha256": digest(report_bytes),
        "protocol_sha256": protocol_digest(protocol),
        "capture_cache_sha256": cache_hashes,
        "identities": identities,
        "arrays": arrays,
        "pooled": pooled,
    }


def paired_change(control, treatment):
    delta = treatment - control
    return {
        "control": distribution(control),
        "treatment": distribution(treatment),
        "treatment_minus_control": {
            **distribution(delta),
            "minimum": float(delta.min()),
        },
        "points": int(delta.size),
        "improved_fraction": float((delta < 0).mean()),
        "worsened_fraction": float((delta > 0).mean()),
        "unchanged_fraction": float((delta == 0).mean()),
    }


def compare_native_trials(control_path, treatment_path):
    control = load_complete_trial(control_path)
    treatment = load_complete_trial(treatment_path)
    control_protocol = control["report"]["protocol"]
    treatment_protocol = treatment["report"]["protocol"]

    if any(control_protocol[key] != treatment_protocol[key] for key in PROTOCOL_KEYS):
        raise ValueError("Native scoring protocols differ between trial arms")

    if control["identities"] != treatment["identities"]:
        raise ValueError("Trial arms have different input pixels or scoring labels")

    per_capture = []
    transitions = {}

    for position, identifier in enumerate(control_protocol["selected_ids"]):
        control_record = control["report"]["per_sample"][position]
        treatment_record = treatment["report"]["per_sample"][position]
        transition = f"{control_record['status']}->{treatment_record['status']}"
        transitions[transition] = transitions.get(transition, 0) + 1
        changes = {
            name: paired_change(
                control["arrays"][name][position],
                treatment["arrays"][name][position],
            )
            for name in ERROR_LENGTHS
        }
        per_capture.append({"id": identifier, "status": transition, "errors": changes})

    primary = {}

    for label, trial in (("control", control), ("treatment", treatment)):
        measured = distribution(trial["pooled"]["dense_source"])
        primary[label] = {
            **measured,
            "achieved": measured["median"] < 1.0 and measured["p95"] < 2.0,
        }

    evidence_keys = (
        "report_path",
        "report_sha256",
        "protocol_sha256",
        "capture_cache_sha256",
    )
    return {
        "schema": "oneshotscan-paired-native-comparison-v1",
        "scope": "fixed repeatedly used development split; no unseen-data claim",
        "captures": 126,
        "points_per_capture": int(np.prod(METRIC_HW)),
        "delta_convention": "treatment minus control; negative means lower error",
        "aggregation": "pooled original lattice errors, including all penalties",
        "identical_input_pixels_and_scoring_labels": True,
        "status_transitions": transitions,
        "native_source_target": primary,
        "evidence": {
            label: {key: trial[key] for key in evidence_keys}
            for label, trial in (("control", control), ("treatment", treatment))
        },
        "pooled_changes": {
            name: paired_change(control["pooled"][name], treatment["pooled"][name])
            for name in ERROR_LENGTHS
        },
        "per_capture": per_capture,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    if arguments.output.exists():
        raise FileExistsError("Paired comparisons require a fresh output file")

    result = compare_native_trials(arguments.control, arguments.treatment)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"

    with arguments.output.open("x") as handle:
        handle.write(encoded)

    print("REPORT", arguments.output)
    print("REPORT_SHA256", digest(encoded.encode()))
    print("NATIVE_SOURCE_TARGET", json.dumps(result["native_source_target"]))


if __name__ == "__main__":
    main()
