"""Post-inference native reliability/coverage audit for repeated-motif cues."""

import argparse
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.inverse_map import inverse_points
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.repeated_motifs import (
    detect_printed_motifs,
    match_repeated_motifs,
    source_affine,
)


COMMON_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
FIXED_MANIFEST_SHA256 = (
    "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
)


def score_motif_locations(motifs, annotation_xy):
    if not motifs:
        return np.empty((0, 2)), np.empty((0, 2, 2)), np.empty(0, dtype=bool)

    reference = np.asarray(annotation_xy, dtype=np.float64)
    points = np.stack([motif.source_xy for motif in motifs])
    _, nearest = cKDTree(reference.reshape(-1, 2)).query(points)
    rows, columns = reference.shape[:2]
    initial = np.column_stack((nearest % columns, nearest // columns)).astype(float)
    backward = SimpleNamespace(xy=reference, valid=np.ones((rows, columns), dtype=bool))
    coordinates, valid = inverse_points(backward, points, initial)
    uv = coordinates / np.array([columns - 1, rows - 1])
    derivatives = []

    for axis in (0, 1):
        offset = np.zeros(2)
        offset[axis] = 1e-5
        lower = np.clip(uv - offset, 0, 1)
        upper = np.clip(uv + offset, 0, 1)
        denominator = upper[:, axis] - lower[:, axis]
        derivative = sample_grid(reference, upper) - sample_grid(reference, lower)
        derivative /= denominator[:, None]
        derivatives.append(derivative)

    jacobians = np.stack(derivatives, axis=-1)
    determinant = np.linalg.det(jacobians)
    valid &= np.isfinite(jacobians).all(axis=(1, 2)) & (determinant > 1e-6)
    return uv, jacobians, valid


def score_matches(motifs, matches, annotation_xy):
    """Annotations are introduced only after all RGB-only match selection."""
    uv, jacobians, valid = score_motif_locations(motifs, annotation_xy)
    records = []
    constrained = set()

    for match in matches:
        cyclic = match.triangle_cycles > 0 and match.triangle_cycle_rms <= 0.5
        record = {
            "first": match.first,
            "second": match.second,
            "correlation": match.correlation,
            "inverse_cycle_rms_patch_px": match.inverse_cycle_rms,
            "triangle_cycles": match.triangle_cycles,
            "triangle_cycle_rms_patch_px": match.triangle_cycle_rms,
            "selected_by_rgb_cycle_rule": cyclic,
            "geometry_supported": bool(valid[match.first] and valid[match.second]),
        }

        if record["geometry_supported"]:
            first = motifs[match.first]
            second = motifs[match.second]
            actual = source_affine(first, second, match)[:2, :2]
            expected = jacobians[match.second] @ np.linalg.inv(jacobians[match.first])
            actual_area = actual / np.sqrt(np.linalg.det(actual))
            expected_area = expected / np.sqrt(np.linalg.det(expected))
            directions = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float) * 10
            raw_residual = directions @ (actual - expected).T
            area_residual = directions @ (actual_area - expected_area).T
            record.update(
                {
                    "relative_linear_error": float(
                        np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                    ),
                    "raw_affine_residual_at_10px_probe": float(
                        np.sqrt(np.mean(np.square(raw_residual).sum(axis=-1)))
                    ),
                    "area_normalized_residual_at_10px_probe": float(
                        np.sqrt(np.mean(np.square(area_residual).sum(axis=-1)))
                    ),
                }
            )

            if cyclic:
                constrained.update((match.first, match.second))

        records.append(record)

    indices = np.asarray(sorted(constrained), dtype=np.int64)
    bins = np.floor(np.clip(uv[indices], 0, 1 - 1e-12) * 16).astype(np.int64)
    occupancy = np.zeros((16, 16), dtype=bool)

    if len(bins):
        occupancy[bins[:, 1], bins[:, 0]] = True

    lattice_source = sample_grid(annotation_xy, unit_lattice(METRIC_HW)).reshape(-1, 2)

    if len(indices):
        source_points = np.stack([motifs[index].source_xy for index in indices])
        distances, _ = cKDTree(source_points).query(lattice_source)
    else:
        distances = np.full(
            len(lattice_source), np.hypot(*np.ptp(annotation_xy, axis=(0, 1)))
        )

    margins = {}

    for name, chosen in {
        "top": (0, slice(None)),
        "bottom": (-1, slice(None)),
        "left": (slice(None), 0),
        "right": (slice(None), -1),
    }.items():
        margins[name] = float(occupancy[chosen].mean())

    selected = [record for record in records if record["selected_by_rgb_cycle_rule"]]
    measured = [record for record in selected if record["geometry_supported"]]
    summary = {
        "motifs": len(motifs),
        "motifs_on_supported_page": int(valid.sum()),
        "registered_pairs": len(matches),
        "cycle_selected_pairs": len(selected),
        "cycle_selected_pairs_outside_geometry_support": len(selected) - len(measured),
        "page_16x16_bins_with_selected_cue_fraction": float(occupancy.mean()),
        "page_outer_bin_cue_coverage": margins,
        "distance_to_nearest_selected_cue_source_px": distribution(distances),
    }

    for key in (
        "relative_linear_error",
        "raw_affine_residual_at_10px_probe",
        "area_normalized_residual_at_10px_probe",
    ):
        summary[key] = distribution([record[key] for record in measured])

    return summary, records


def save_rgb_matches(output, photo, motifs, matches):
    output.mkdir()
    write_rgb(output / "input.png", photo)
    overlay = np.rint(photo * 255).astype(np.uint8)
    density = np.zeros(photo.shape[:2], dtype=np.float32)
    selected = [
        match
        for match in matches
        if match.triangle_cycles > 0 and match.triangle_cycle_rms <= 0.5
    ]
    selected.sort(key=lambda match: match.correlation, reverse=True)

    for match in selected:
        for index in (match.first, match.second):
            point = tuple(np.rint(motifs[index].source_xy).astype(int))
            cv2.circle(density, point, 4, float(match.correlation), -1)

    for match in selected[:150]:
        first = tuple(np.rint(motifs[match.first].source_xy).astype(int))
        second = tuple(np.rint(motifs[match.second].source_xy).astype(int))
        cv2.line(overlay, first, second, (30, 185, 70), 1, cv2.LINE_AA)
        cv2.circle(overlay, first, 3, (245, 30, 25), -1, cv2.LINE_AA)
        cv2.circle(overlay, second, 3, (245, 30, 25), -1, cv2.LINE_AA)

    write_rgb(output / "rgb-only-matches.png", overlay)
    # ECC can exceed one slightly through roundoff; clip the PNG display only.
    write_rgb(output / "actual-motif-score-locations.png", np.clip(density, 0, 1))
    np.savez_compressed(
        output / "rgb-only-constraints.npz",
        motif_source_xy=np.asarray([motif.source_xy for motif in motifs]).reshape(
            -1, 2
        ),
        match_indices=np.asarray(
            [(match.first, match.second) for match in matches]
        ).reshape(-1, 2),
        match_source_affine=np.asarray(
            [
                source_affine(motifs[match.first], motifs[match.second], match)
                for match in matches
            ]
        ).reshape(-1, 3, 3),
        match_correlation=np.asarray([match.correlation for match in matches]),
        match_cycle_selected=np.asarray(
            [
                match.triangle_cycles > 0 and match.triangle_cycle_rms <= 0.5
                for match in matches
            ]
        ),
    )


def run_probe(manifest, native_rgb_root, output, *, all_captures=False):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Motif probe requires a new output directory")

    if file_hash(manifest) != FIXED_MANIFEST_SHA256:
        raise ValueError("Motif probe requires the fixed expanded provenance manifest")

    sources = (
        Path(__file__),
        Path(__file__).parents[1] / "geometry/repeated_motifs.py",
    )
    source_hashes = {str(path): file_hash(path) for path in sources}
    started = time.monotonic()
    pages = RGBPages(manifest, "validation")
    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if all_captures or entry["id"] in COMMON_IDS
    ]

    if len(pages) != 126 or (not all_captures and len(indices) != 3):
        raise ValueError("The fixed native development split is incomplete")

    cv2.setNumThreads(1)
    output.mkdir()
    records = []

    for index in indices:
        entry = pages.entries[index]
        photo, _, xy, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        motifs = detect_printed_motifs(photo)
        matches, inference = match_repeated_motifs(motifs)
        summary, pair_scores = score_matches(motifs, matches, xy)
        record = {
            "id": entry["id"],
            "composition": composition,
            "rgb_inference": inference,
            "post_inference_summary": summary,
        }
        records.append(record)
        write_json(output / f"{entry['id']}-post-inference-scores.json", pair_scores)

        if entry["id"] in COMMON_IDS:
            save_rgb_matches(output / entry["id"], photo, motifs, matches)

        print("CASE", entry["id"], "SUMMARY", summary, flush=True)

    if any(file_hash(path) != digest for path, digest in source_hashes.items()):
        raise RuntimeError("Motif probe source changed during execution")

    report = {
        "experiment": "RGB-only repeated-motif constraint reliability and coverage",
        "qualifying_scanner_result": False,
        "complete_geometry_pipeline_implemented": False,
        "inference_input": "ordinary unmarked RGB photograph only",
        "annotation_role": "post-inference differential and coverage diagnostics only",
        "differential_probe_warning": "Local 10px affine residuals are not native mapping accuracy",
        "font_scale_ambiguity": "Area normalization removes scale changes but does not identify font style or paper geometry",
        "manifest_sha256": file_hash(manifest),
        "source_hashes": source_hashes,
        "captures": len(records),
        "wall_seconds": time.monotonic() - started,
        "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
        "records": records,
    }
    write_json(output / "report.json", report)
    print("REPORT", output / "report.json", flush=True)
    print("REPORT_SHA256", file_hash(output / "report.json"), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--native-rgb-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--all-captures", action="store_true")
    arguments = parser.parse_args()
    run_probe(
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
        all_captures=arguments.all_captures,
    )


if __name__ == "__main__":
    main()
