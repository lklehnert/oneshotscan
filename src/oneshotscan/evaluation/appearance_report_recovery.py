"""Recover a complete appearance-scanner report from immutable capture errors."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.geometry_recovery import (
    ERROR_LENGTHS,
    GeometryEvaluationJournal,
    capture_identity,
)
from oneshotscan.evaluation.geometry_regions import add_mapping_regions
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    distribution,
    rejected_errors,
)
from oneshotscan.evaluation.rgb_scanner import (
    EXAMPLE_IDS,
    sha256,
    summarize_rgb_captures,
)


SCORING_SOURCES = (
    "data/native_rgb_data.py",
    "data/rgb_data.py",
    "evaluation/photo_geometry.py",
    "evaluation/photo_geometry_metrics.py",
    "evaluation/geometry_regions.py",
    "evaluation/geometry_recovery.py",
    "roi/folds.py",
)
ERROR_RECORD_FIELDS = {
    "grid_source": "grid_error_source_px",
    "grid_normalized": "grid_error_320eq_px",
    "dense_source": "map_error_source_px",
    "dense_normalized": "map_error_320eq_px",
}


def verify_frozen_sources(protocol, frozen_source):
    frozen_package = Path(frozen_source).resolve() / "src/oneshotscan"
    current_package = Path(__file__).resolve().parents[1]
    recorded = protocol["pipeline_source_sha256"]

    for relative, expected in recorded.items():
        path = (frozen_package / relative).resolve()

        if not path.is_relative_to(frozen_package) or sha256(path) != expected:
            raise ValueError("The frozen inference source identity changed")

    for relative in SCORING_SOURCES:
        if (
            relative not in recorded
            or sha256(current_package / relative) != recorded[relative]
        ):
            raise ValueError("Recovery requires unchanged composition and scoring code")

    return current_package


def validate_recovery_protocol(protocol, manifest, checkpoint, entries):
    identifiers = [entry["id"] for entry in entries]
    required = {
        "schema": "oneshotscan-rgb-scanner-native-evaluation-v1",
        "manifest_sha256": sha256(manifest),
        "model_sha256": {"appearance_map": sha256(checkpoint)},
        "input_contract": ["ordinary unmarked RGB photograph"],
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_supplied": False,
        "manual_page_dimensions_supplied": False,
        "composition_frame": "native-capture",
        "isotropic_augmentation": True,
        "metric_grid_hw": list(METRIC_HW),
        "selected_ids": identifiers,
        "saved_example_ids": list(EXAMPLE_IDS),
        "complete_validation_split": True,
    }

    if len(identifiers) != 126 or len(set(identifiers)) != 126:
        raise ValueError("Recovery requires all 126 distinct development captures")

    if any(protocol.get(key) != value for key, value in required.items()):
        raise ValueError("Recovery protocol, source manifest or checkpoint changed")

    if protocol["method"]["checkpoint"] != str(Path(checkpoint).resolve()):
        raise ValueError("The explicit checkpoint differs from the recorded model")


def validate_cached_scores(record, errors, image):
    if record["status"] == "ok":
        for name, field in ERROR_RECORD_FIELDS.items():
            if distribution(errors[name]) != record[field]:
                raise ValueError(
                    "Cached error arrays disagree with their recorded scores"
                )
    else:
        expected = rejected_errors(image)

        if any(
            not np.array_equal(errors[name], values)
            for name, values in expected.items()
        ):
            raise ValueError("Rejected captures must retain their full penalties")


def recover_appearance_report(
    manifest, native_rgb_root, output, *, frozen_source, checkpoint
):
    """Recompute input identities and pool saved errors without scanner inference."""
    started = time.perf_counter()
    output = Path(output)
    protocol = json.loads((output / "protocol.json").read_text())
    pages = RGBPages(manifest, "validation")
    validate_recovery_protocol(protocol, manifest, checkpoint, pages.entries)
    package = verify_frozen_sources(protocol, frozen_source)
    journal = GeometryEvaluationJournal(output, protocol, resume=True)
    original_records = json.loads((output / "records.json").read_text())
    capture_paths = sorted((output / "capture-errors").glob("*.npz"))

    if len(capture_paths) != 126 or len(original_records) != 126:
        raise ValueError("Recovery requires a complete 126-capture error journal")

    for identifier in EXAMPLE_IDS:
        example = output / "examples" / identifier

        if (
            not (example / "diagnostics.json").is_file()
            or not (example / "input.png").is_file()
        ):
            raise ValueError("A saved comparison example is missing")

    protected_paths = [
        output / "protocol.json",
        output / "records.json",
        *capture_paths,
        *(path for path in (output / "examples").rglob("*") if path.is_file()),
    ]
    before = {str(path.relative_to(output)): sha256(path) for path in protected_paths}
    pooled = {name: [] for name in ERROR_LENGTHS}
    pooled_regions = {}
    records = []

    for position, entry in enumerate(pages.entries):
        image, _, xy, composition = native_validation_composition(
            pages, position, native_rgb_root, isotropic_augmentation=True
        )
        xyz = pages.samples[position]["xyz"]
        identity = capture_identity(entry["id"], image, xy, xyz, composition)
        recovered = journal.load(position, identity)

        if recovered is None:
            raise ValueError("A complete capture error array is missing")

        record, errors = recovered

        if record != original_records[position]:
            raise ValueError("Journal and records file disagree")

        validate_cached_scores(record, errors, image)
        add_mapping_regions(record, pooled_regions, xy, xyz, errors)

        if record != original_records[position]:
            raise ValueError("Recomputed region labels differ from the saved record")

        for name, values in errors.items():
            pooled[name].extend(values.tolist())

        records.append(record)

    after = {str(path.relative_to(output)): sha256(path) for path in protected_paths}

    if before != after:
        raise ValueError("Recovery modified an original capture artifact")

    report = summarize_rgb_captures(protocol, records, pooled, pooled_regions)
    report["resource_scope"] = (
        "cache-only recovery process; inference memory was not measured here"
    )
    report["report_recovery"] = {
        "schema": "oneshotscan-appearance-report-recovery-v1",
        "reason": "original report aggregation required an unrecorded total-timing field",
        "inference_rerun": False,
        "capture_identities_recomputed": len(records),
        "error_arrays_reused": True,
        "pooled_error_points": {name: len(values) for name, values in pooled.items()},
        "original_artifact_sha256": before,
        "frozen_source": str(Path(frozen_source).resolve()),
        "postprocessing_source_sha256": {
            relative: sha256(package / relative)
            for relative in (
                "evaluation/appearance_report_recovery.py",
                "evaluation/rgb_scanner.py",
                *SCORING_SOURCES,
            )
        },
        "wall_seconds": time.perf_counter() - started,
    }
    temporary = output / "report-recovery.tmp.json"

    if temporary.exists():
        raise FileExistsError("Inspect the existing recovery temporary file")

    write_json(temporary, report)
    os.link(temporary, output / "report.json")
    temporary.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frozen-source", required=True)
    parser.add_argument("--checkpoint", required=True)
    report = recover_appearance_report(**vars(parser.parse_args()))
    keys = (
        "captures",
        "accepted",
        "rejected",
        "map_error_source_px_all_captures",
        "all_source_replay_exact",
        "target",
    )
    print(json.dumps({key: report[key] for key in keys}))


if __name__ == "__main__":
    main()
