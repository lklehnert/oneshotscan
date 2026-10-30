"""Annotation-assisted falsification of a fixed-font geometric likelihood."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.glyph_support import track_glyph_boxes
from oneshotscan.geometry.glyph_templates import (
    build_glyph_bank,
    glyph_boxes,
    glyph_distances,
    masks_at_boxes,
)


MANIFEST_SHA256 = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
COMMON_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
DEFAULT_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
)


def remap_supported(photo, mapping):
    upper = np.array(photo.shape[1::-1]) - 1

    if not np.isfinite(mapping).all() or (mapping < 0).any() or (mapping > upper).any():
        raise ValueError("A glyph-likelihood candidate lost source-frame support")

    return cv2.remap(
        photo,
        mapping[..., 0].astype(np.float32),
        mapping[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )


def oracle_frame(photo, annotation_xy, xyz, *, long_edge=1400):
    corners = annotation_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(-1)))
    reference = np.rot90(annotation_xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    ratio = float(width / height)
    output_hw = (
        (long_edge, max(64, round(long_edge * ratio)))
        if ratio <= 1
        else (max(64, round(long_edge / ratio)), long_edge)
    )
    uv = unit_lattice(output_hw)
    mapping = sample_grid(reference, uv)
    return remap_supported(photo, mapping), mapping, uv


def perturbations(uv):
    u, v = uv[..., 0], uv[..., 1]
    envelope = np.sin(np.pi * u) * np.sin(np.pi * v)
    fields = {
        "horizontal_bulge": np.stack((envelope, np.zeros_like(envelope)), -1),
        "vertical_bulge": np.stack((np.zeros_like(envelope), envelope), -1),
        "alternating_shear": np.stack(
            (envelope * np.sin(2 * np.pi * v), np.zeros_like(envelope)), -1
        ),
    }

    for field in fields.values():
        field[[0, -1]] = 0
        field[:, [0, -1]] = 0
        field /= np.linalg.norm(field, axis=-1).max()

    return fields


def screen_capture(photo, xy, xyz, bank):
    rectified, mapping, uv = oracle_frame(photo, xy, xyz)
    boxes = glyph_boxes(rectified)

    if not len(boxes):
        return (
            {"status": "no_glyphs", "glyph_count": 0, "comparisons": []},
            rectified,
            None,
        )

    reference = glyph_distances(masks_at_boxes(rectified, boxes), bank)
    reference_score = float(reference["scores"].mean())
    comparisons = []
    best_wrong = None
    best_delta = 0.0

    for mode, direction in perturbations(uv).items():
        for amplitude in (0.5, 2.0, 8.0, 32.0):
            for sign in (-1, 1):
                displacement = amplitude * sign * direction
                candidate_map = mapping + displacement
                comparison = {
                    "mode": mode,
                    "amplitude_source_px": amplitude,
                    "sign": sign,
                    "glyph_count": len(boxes),
                    "known_error_source_px": distribution(
                        np.linalg.norm(displacement, axis=-1).ravel()
                    ),
                }

                try:
                    candidate = remap_supported(photo, candidate_map)
                    tracked_boxes, tracking_error = track_glyph_boxes(
                        mapping, candidate_map, boxes
                    )
                    result = glyph_distances(
                        masks_at_boxes(candidate, tracked_boxes), bank
                    )
                    delta = float(result["scores"].mean()) - reference_score
                    comparison.update(
                        status="ok",
                        score_delta=delta,
                        correct_map_preferred=delta > 0,
                        missing_glyphs=int(result["missing"].sum()),
                        maximum_center_tracking_error_source_px=tracking_error,
                        reference_label_retained_fraction=float(
                            np.mean(np.array(result["labels"]) == reference["labels"])
                        ),
                        glyph_win_fraction=float(
                            (result["scores"] > reference["scores"]).mean()
                        ),
                    )

                    if delta < best_delta:
                        best_delta = delta
                        best_wrong = candidate

                except ValueError as error:
                    comparison.update(status="unsupported", reason=str(error))

                comparisons.append(comparison)

    display = rectified.copy()

    for x, y, width, height in boxes:
        cv2.rectangle(display, (x, y), (x + width, y + height), (1.0, 0.1, 0.1), 1)

    return (
        {
            "status": "ok",
            "glyph_count": len(boxes),
            "reference_score": reference_score,
            "reference_missing_glyphs": int(reference["missing"].sum()),
            "reference_labels": reference["labels"],
            "glyph_boxes": boxes.tolist(),
            "comparisons": comparisons,
        },
        display,
        best_wrong,
    )


def summarize(records):
    groups = defaultdict(list)

    for record in records:
        for comparison in record.get("comparisons", []):
            groups[str(comparison["amplitude_source_px"])].append(comparison)

    result = {}

    for amplitude, comparisons in groups.items():
        supported = [case for case in comparisons if case["status"] == "ok"]
        result[amplitude] = {
            "comparisons": len(comparisons),
            "supported_comparisons": len(supported),
            "correct_preferred_supported_fraction": (
                float(np.mean([case["correct_map_preferred"] for case in supported]))
                if supported
                else None
            ),
            "correct_preferred_all_fraction": float(
                np.mean(
                    [case.get("correct_map_preferred", False) for case in comparisons]
                )
            ),
            "score_delta": (
                distribution([case["score_delta"] for case in supported])
                if supported
                else None
            ),
        }

    return result


def run_screen(manifest, native_rgb_root, output, *, all_captures=False):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Glyph screening requires a new output directory")

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("Glyph screening requires the fixed provenance manifest")

    source_paths = [
        Path(__file__),
        Path(__file__).parents[1] / "geometry/glyph_templates.py",
    ]
    source_hashes = {str(path): file_hash(path) for path in source_paths}
    bank = build_glyph_bank(DEFAULT_FONTS)
    pages = RGBPages(manifest, "validation")
    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if all_captures or entry["id"] in COMMON_IDS
    ]

    if len(pages) != 126 or len(indices) != (126 if all_captures else 3):
        raise ValueError("Glyph screening has an incomplete fixed development split")

    output.mkdir()
    cv2.setNumThreads(1)
    started = time.monotonic()
    records = []

    for index in indices:
        entry = pages.entries[index]
        photo, _, xy, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        record = {"id": entry["id"], "composition": composition}

        try:
            scores, display, wrong = screen_capture(
                photo, xy, pages.samples[index]["xyz"], bank
            )
            record.update(scores)

            if entry["id"] in COMMON_IDS:
                case = output / entry["id"]
                case.mkdir()
                write_rgb(case / "input.png", photo)
                write_rgb(case / "oracle-glyph-locations.png", np.clip(display, 0, 1))

                if wrong is not None:
                    write_rgb(case / "lower-font-score-wrong-map.png", wrong)

        except ValueError as error:
            record.update(status="unsupported", reason=str(error), comparisons=[])

        records.append(record)
        write_json(output / "partial.json", {"records": records})

    if any(file_hash(path) != digest for path, digest in source_hashes.items()):
        raise RuntimeError("Glyph experiment source changed during execution")

    report = {
        "experiment": "material-tracked fixed-font likelihood falsification",
        "qualifying_scanner_result": False,
        "annotation_role": "reference mapping/aspect and perturbations for diagnostic only",
        "glyph_support": "fixed physical glyph centers, tracked using known candidate maps; missing glyphs penalized",
        "font_hashes": bank.font_hashes,
        "template_count": len(bank.labels),
        "manifest_sha256": file_hash(manifest),
        "source_hashes": source_hashes,
        "captures": len(records),
        "captures_without_glyphs": sum(
            case["status"] == "no_glyphs" for case in records
        ),
        "unsupported_captures": sum(
            case["status"] == "unsupported" for case in records
        ),
        "summary": summarize(records),
        "records": records,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "report.json", report)
    print("REPORT", output / "report.json", flush=True)
    print("REPORT_SHA256", file_hash(output / "report.json"), flush=True)
    print("SUMMARY", report["summary"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--native-rgb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-captures", action="store_true")
    args = parser.parse_args()
    run_screen(**vars(args))


if __name__ == "__main__":
    main()
