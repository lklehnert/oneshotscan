"""Annotation-assisted reconstruction and sensitivity of mapping connections."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.fixed_training import canonical_target
from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.mapping_connection import (
    connection_targets,
    gauge_indices,
    reconstruct_connection,
)


MANIFEST_SHA256 = "24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286"
EXAMPLES = ("08_00010_1", "08_00018_1", "10_00041_1")
SCORE_HW = (177, 121)


def errors_with_support(predicted, reference, source_hw):
    extent = np.asarray(source_hw[::-1], dtype=float) - 1
    supported = (
        np.isfinite(predicted).all(axis=-1)
        & (predicted >= 0).all(axis=-1)
        & (predicted <= extent).all(axis=-1)
    )
    difference = predicted - reference
    source_error = np.linalg.norm(difference, axis=-1)
    equivalent_error = np.linalg.norm(
        difference * (320 / np.asarray(source_hw[::-1])), axis=-1
    )
    source_error[~supported] = float(np.hypot(*source_hw))
    equivalent_error[~supported] = float(np.hypot(320, 320))
    return source_error, equivalent_error, supported


def audit_capture(reference_xy, source_hw, grid_hw, *, seed):
    extent = np.asarray(source_hw[::-1], dtype=float) - 1
    expected = sample_grid(reference_xy, unit_lattice(SCORE_HW))
    coarse = sample_grid(reference_xy, unit_lattice(grid_hw)) / extent
    coefficients = connection_targets(coarse)
    anchors = coarse.reshape(-1, 2)[gauge_indices(grid_hw)]
    random = np.random.default_rng(seed)
    noisy_anchors = anchors + random.normal(0, 0.5, anchors.shape) / extent
    variants = {
        "coordinate_interpolation": None,
        "exact_connection": (coefficients, anchors),
        "zero_connection": (np.zeros_like(coefficients), anchors),
        "connection_2percent_scale_bias": (1.02 * coefficients, anchors),
        "connection_additive_sigma_0.01": (
            coefficients + random.normal(0, 0.01, coefficients.shape),
            anchors,
        ),
        "gauge_anchor_sigma_half_native_pixel": (coefficients, noisy_anchors),
    }
    records = {}
    arrays = {"reference_native_xy": expected, "connection": coefficients}
    errors = {}

    for name, supplied in variants.items():
        started = time.monotonic()
        diagnostics = {}

        if supplied is None:
            mapping = coarse * extent
        else:
            reconstruction = reconstruct_connection(*supplied)
            mapping = reconstruction.mapping * extent
            diagnostics = {
                "weighted_equation_residual_rms": reconstruction.residual_rms,
                "anchor_error_max_normalized": reconstruction.anchor_error_max,
            }

        predicted = sample_grid(mapping, unit_lattice(SCORE_HW))
        source_error, equivalent_error, supported = errors_with_support(
            predicted, expected, source_hw
        )
        errors[name] = {"source_px": source_error, "320eq_px": equivalent_error}
        records[name] = {
            "error_source_px_all_sites": distribution(source_error.ravel()),
            "error_320eq_px_all_sites": distribution(equivalent_error.ravel()),
            "supported_fraction": float(supported.mean()),
            "diagnostics": diagnostics,
            "wall_seconds": time.monotonic() - started,
        }
        arrays[name] = mapping

    records["connection_coefficient_absolute"] = distribution(
        np.abs(coefficients).ravel()
    )
    return records, errors, arrays


def audit(
    manifest, rgb_root, output, *, examples_only=False, grid_rows=33, grid_columns=25
):
    manifest, output = Path(manifest), Path(output)

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The provenance-checked native-frame manifest changed")

    if output.exists():
        raise FileExistsError("Connection audits require a new output directory")

    pages = RGBPages(manifest, "validation")

    if (
        len(pages.entries) != 126
        or len({entry["id"] for entry in pages.entries}) != 126
    ):
        raise ValueError(
            "Connection controls must retain the complete fixed126 protocol"
        )

    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if not examples_only or entry["id"] in EXAMPLES
    ]
    output.mkdir()
    records = []
    pooled = {}
    failures = []
    started = time.monotonic()
    grid_hw = (grid_rows, grid_columns)

    with (output / "records.jsonl").open("x") as journal:
        for index in indices:
            identifier = pages.entries[index]["id"]
            photo, _, xy, _ = native_validation_composition(
                pages, index, rgb_root, isotropic_augmentation=True
            )
            reference_xy, _ = canonical_target(xy, pages.samples[index]["xyz"])
            record = {
                "id": identifier,
                "source_hw": list(photo.shape[:2]),
                "input_rgb_float_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
            }

            try:
                measured, errors, arrays = audit_capture(
                    reference_xy, photo.shape[:2], grid_hw, seed=30217 + index
                )
            except ValueError as error:
                record.update(status="failed", reason=str(error))
                failures.append(identifier)
            else:
                record.update(status="ok", variants=measured)

                for name, frames in errors.items():
                    destination = pooled.setdefault(
                        name, {"source_px": [], "320eq_px": []}
                    )

                    for frame, values in frames.items():
                        destination[frame].append(values.ravel())

                if identifier in EXAMPLES:
                    np.savez_compressed(output / f"{identifier}-arrays.npz", **arrays)

            records.append(record)
            journal.write(json.dumps(record) + "\n")
            journal.flush()
            print(
                json.dumps({"id": identifier, "status": record["status"]}), flush=True
            )

    for record in records:
        if record["status"] != "failed":
            continue

        for frames in pooled.values():
            frames["source_px"].append(
                np.full(np.prod(SCORE_HW), np.hypot(*record["source_hw"]))
            )
            frames["320eq_px"].append(np.full(np.prod(SCORE_HW), np.hypot(320, 320)))

    summary = {
        name: {
            frame: distribution(np.concatenate(values))
            for frame, values in frames.items()
        }
        for name, frames in pooled.items()
    }
    report = {
        "schema": "oneshotscan-mapping-connection-control-v1",
        "scope": "annotation-assisted representation and noise sensitivity",
        "qualifies_scanner_accuracy": False,
        "annotation_role": "entire mapping and three gauge anchors supplied to every arm",
        "input_contract_at_future_inference": "RGB only; connection and anchors must be inferred",
        "manifest_sha256": file_hash(manifest),
        "grid_hw": list(grid_hw),
        "scoring_hw": list(SCORE_HW),
        "captures": len(records),
        "failed_captures": failures,
        "failure_and_unsupported_penalties_included": True,
        "summary": summary,
        "records": records,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "report.json", report)
    print(
        "REPORT", output / "report.json", file_hash(output / "report.json"), flush=True
    )
    print("SUMMARY", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--examples-only", action="store_true")
    parser.add_argument("--grid-rows", type=int, default=33)
    parser.add_argument("--grid-columns", type=int, default=25)
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
