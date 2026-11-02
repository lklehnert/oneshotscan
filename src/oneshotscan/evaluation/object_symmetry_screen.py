"""Falsify a source-RGB-selected, single-object symmetry cue on native photos."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import distribution
from oneshotscan.geometry.contrast_outline import detect_contrast_outline
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.object_symmetry import (
    score_transferred_objects,
    select_symmetry_objects,
)
from oneshotscan.geometry.source_regions import TriangleTransfer


MANIFEST_SHA256 = "24d17eb7f91e2f7fc3500551670b21705062931f742eb02315fef44278107286"
EXAMPLES = ("08_00010_1", "08_00018_1", "10_00041_1")
AMPLITUDES = (0.5, 2.0, 8.0, 32.0)


def displacement_modes(grid_hw):
    specification = GridSpec(*grid_hw)
    uv = specification.uv().reshape(*grid_hw, 2)
    u, v = uv[..., 0], uv[..., 1]
    envelope = np.sin(np.pi * u) * np.sin(np.pi * v)
    zero = np.zeros_like(envelope)
    modes = {
        "horizontal_bulge": np.stack((envelope, zero), axis=-1),
        "vertical_bulge": np.stack((zero, envelope), axis=-1),
        "alternating_shear": np.stack(
            (np.sin(2 * np.pi * v) * envelope, zero), axis=-1
        ),
    }

    for field in modes.values():
        field[[0, -1]] = 0
        field[:, [0, -1]] = 0
        field /= np.linalg.norm(field, axis=-1).max()

    return modes


def score_mapping(objects, backward_xy):
    specification = GridSpec(*backward_xy.shape[:2])
    transfer = TriangleTransfer(
        backward_xy.reshape(-1, 2),
        specification.uv(),
        specification.triangles(),
        reject_flips=True,
    )
    return score_transferred_objects(objects, transfer)


def compare_scores(reference, reference_support, candidate, candidate_support):
    support = reference_support & candidate_support

    if support.sum() < 4:
        return {
            "status": "insufficient_common_objects",
            "common_objects": int(support.sum()),
        }

    reference_score = float(np.mean(reference[support]))
    candidate_score = float(np.mean(candidate[support]))
    return {
        "status": "ok",
        "common_objects": int(support.sum()),
        "correct_map_score": reference_score,
        "perturbed_map_score": candidate_score,
        "score_delta": candidate_score - reference_score,
        "correct_map_preferred": candidate_score > reference_score + 1e-12,
        "tie": abs(candidate_score - reference_score) <= 1e-12,
    }


def screen_capture(photo, annotation_xy):
    # This frontend sees only ordinary RGB; annotations enter after selection.
    outline = detect_contrast_outline(photo)
    objects = select_symmetry_objects(photo, page_mask=outline.mask)
    source_errors = np.array([item.source_symmetry_error for item in objects])
    reference, reference_support = score_mapping(objects, annotation_xy)
    comparisons = []

    for mode, field in displacement_modes(annotation_xy.shape[:2]).items():
        for amplitude in AMPLITUDES:
            for sign in (-1, 1):
                candidate_xy = annotation_xy + sign * amplitude * field
                candidate, support = score_mapping(objects, candidate_xy)
                comparison = compare_scores(
                    reference, reference_support, candidate, support
                )
                comparison.update(
                    mode=mode,
                    amplitude_source_px=amplitude,
                    sign=sign,
                    candidate_unsupported_objects=int((~support).sum()),
                    boundary_mapping_unchanged=bool(
                        np.array_equal(candidate_xy[[0, -1]], annotation_xy[[0, -1]])
                        and np.array_equal(
                            candidate_xy[:, [0, -1]], annotation_xy[:, [0, -1]]
                        )
                    ),
                )
                comparisons.append(comparison)

    supported_source = source_errors[reference_support]
    record = {
        "selected_objects": len(objects),
        "reference_supported_objects": int(reference_support.sum()),
        "reference_unsupported_objects": int((~reference_support).sum()),
        "source_selected_half_turn_errors": (
            distribution(source_errors) if len(source_errors) else None
        ),
        "correct_material_half_turn_errors": (
            distribution(reference[reference_support])
            if reference_support.any()
            else None
        ),
        "fraction_rectification_improves_source_selected_objects": (
            float(np.mean(reference[reference_support] < supported_source))
            if reference_support.any()
            else None
        ),
        "comparisons": comparisons,
    }
    return record, objects


def summarize(records):
    grouped = defaultdict(list)

    for record in records:
        for comparison in record.get("comparisons", []):
            grouped[str(comparison["amplitude_source_px"])].append(comparison)

    summary = {}

    for amplitude in AMPLITUDES:
        comparisons = grouped[str(amplitude)]
        supported = [item for item in comparisons if item["status"] == "ok"]
        preferred = sum(item["correct_map_preferred"] for item in supported)
        summary[str(amplitude)] = {
            "expected_comparisons": 6 * len(records),
            "supported_comparisons": len(supported),
            "correct_preferred_supported_fraction": (
                preferred / len(supported) if supported else None
            ),
            "correct_preferred_all_fraction": preferred / (6 * len(records)),
            "ties": sum(item["tie"] for item in supported),
            "score_delta": (
                distribution(np.array([item["score_delta"] for item in supported]))
                if supported
                else None
            ),
        }

    return summary


def screen(manifest, rgb_root, output, *, examples_only=False):
    manifest, output = Path(manifest), Path(output)

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("The fixed native-frame manifest identity changed")

    if output.exists():
        raise FileExistsError("Symmetry screens require a new experiment directory")

    pages = RGBPages(manifest, "validation")

    if len(pages.entries) != 126:
        raise ValueError("The screen requires the fixed126 development protocol")

    output.mkdir()
    records = []
    started = time.monotonic()

    with (output / "records.jsonl").open("x") as journal:
        for index, entry in enumerate(pages.entries):
            if examples_only and entry["id"] not in EXAMPLES:
                continue

            photo, _, xy, _ = native_validation_composition(
                pages, index, rgb_root, isotropic_augmentation=True
            )
            record = {
                "id": entry["id"],
                "source_hw": list(photo.shape[:2]),
                "input_rgb_float_sha256": hashlib.sha256(photo.tobytes()).hexdigest(),
            }

            try:
                measured, objects = screen_capture(photo, xy)
            except ValueError as error:
                record.update(status="frontend_failed", reason=str(error))
            else:
                record.update(status="measured", **measured)

                if entry["id"] in EXAMPLES:
                    overlay = photo.copy()

                    for item in objects:
                        cv2.polylines(
                            overlay,
                            [np.rint(item.source_contour_xy).astype(np.int32)],
                            True,
                            (1.0, 0.15, 0.05),
                            1,
                        )

                    write_rgb(output / f'{entry["id"]}-input.png', photo)
                    write_rgb(output / f'{entry["id"]}-selected-objects.png', overlay)
                    write_json(
                        output / f'{entry["id"]}-objects.json',
                        [
                            {
                                "source_contour_xy": item.source_contour_xy.tolist(),
                                "source_radius_px": item.source_radius_px,
                                "source_half_turn_error": item.source_symmetry_error,
                            }
                            for item in objects
                        ],
                    )

            records.append(record)
            journal.write(json.dumps(record) + "\n")
            journal.flush()
            print(
                json.dumps({"id": entry["id"], "status": record["status"]}), flush=True
            )

    report = {
        "schema": "oneshotscan-single-object-half-turn-screen-v1",
        "scope": "non-ML cue sensitivity; annotation-assisted candidate comparisons",
        "qualifies_scanner_accuracy": False,
        "feature_selection_inputs": ["ordinary unmarked RGB photograph"],
        "feature_selection_uses_learned_weights": False,
        "feature_selection_uses_geometry_annotations": False,
        "annotations_used_after_frozen_selection": True,
        "cannot_identify": ["global affine gauge", "paper aspect ratio"],
        "manifest_sha256": file_hash(manifest),
        "captures": len(records),
        "frontend_failed_captures": sum(
            item["status"] == "frontend_failed" for item in records
        ),
        "selected_objects": sum(item.get("selected_objects", 0) for item in records),
        "summary": summarize(records),
        "records": records,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "report.json", report)
    print(
        "REPORT", output / "report.json", file_hash(output / "report.json"), flush=True
    )
    print("SUMMARY", json.dumps(report["summary"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--examples-only", action="store_true")
    screen(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
