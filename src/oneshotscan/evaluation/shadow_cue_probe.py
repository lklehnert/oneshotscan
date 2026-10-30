"""Native-photo evidence screen for the fresh RGB-only cast-shadow hypothesis."""

import argparse
import hashlib
from pathlib import Path
import resource
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.data.io import read_rgb, write_json, write_rgb
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.cast_shadows import cast_shadow_evidence, ray_pair_residuals


MANIFEST_SHA256 = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
COMMON_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
SCORE_HW = (177, 121)


def dense_label_boundary(xy, *, maximum_spacing=0.25):
    """Densify only scoring annotations; never called by the RGB detector."""
    sides = (xy[0], xy[:, -1], xy[-1, ::-1], xy[::-1, 0])
    points = []
    side_indices = []

    for side_index, side in enumerate(sides):
        for first, second in zip(side[:-1], side[1:], strict=True):
            count = max(
                1, int(np.ceil(np.linalg.norm(second - first) / maximum_spacing))
            )
            fraction = np.arange(count) / count
            points.append(first + fraction[:, None] * (second - first))
            side_indices.append(np.full(count, side_index))

    return np.concatenate(points), np.concatenate(side_indices)


def post_inference_diagnostic(evidence, xy, source_hw):
    """Measure only cue locations/coverage; no verified shadow labels exist."""
    boundary, sides = dense_label_boundary(np.asarray(xy, dtype=float))
    reference_grid = sample_grid(xy, unit_lattice(SCORE_HW)).reshape(-1, 2)
    diagonal = float(np.hypot(*source_hw))

    if len(evidence.page_points):
        edge_error = cKDTree(boundary).query(evidence.page_points)[0]
    else:
        edge_error = np.full(1024, diagonal)

    if len(evidence.selected_pairs):
        selected_page_points = evidence.page_points[evidence.selected_pairs[:, 0]]
        nearest_boundary, nearest_indices = cKDTree(boundary).query(
            selected_page_points
        )
        cue_tree = cKDTree(selected_page_points)
        boundary_distance = cue_tree.query(boundary)[0]
        grid_distance = cue_tree.query(reference_grid)[0]
        counts = np.bincount(sides[nearest_indices], minlength=4).tolist()
        selected_boundary_error = distribution(nearest_boundary)
        ray_residual = distribution(
            ray_pair_residuals(
                evidence.page_points,
                evidence.shadow_points,
                evidence.selected_pairs,
                evidence.projected_light,
            )
        )
    else:
        boundary_distance = np.full(len(boundary), diagonal)
        grid_distance = np.full(len(reference_grid), diagonal)
        counts = [0, 0, 0, 0]
        selected_boundary_error = None
        ray_residual = None

    return {
        "all_detected_page_point_boundary_distance_source_px": distribution(edge_error),
        "selected_page_point_boundary_distance_source_px": selected_boundary_error,
        "selected_pairs_nearest_material_side_counts": dict(
            zip(("top", "right", "bottom", "left"), counts, strict=True)
        ),
        "full_boundary_within_two_px_of_selected_page_point_fraction": float(
            (boundary_distance <= 2).mean()
        ),
        "nearest_selected_page_point_from_material_grid_source_px": distribution(
            grid_distance
        ),
        "selected_pair_light_ray_residual_source_px": ray_residual,
        "shadow_correspondence_correctness_measured": False,
        "mapping_error_measured": False,
    }, grid_distance


def save_example(output, identifier, photo, evidence, *, reference_gallery=None):
    """Save native RGB and actual candidate coordinates without rectification."""
    output.mkdir(parents=True, exist_ok=True)
    input_path = output / f"{identifier}-input.png"
    write_rgb(input_path, photo)
    reference_equal = None

    if reference_gallery is not None:
        reference = Path(reference_gallery) / f"{identifier}-input.png"

        if reference.is_file():
            reference_equal = bool(
                np.array_equal(read_rgb(input_path), read_rgb(reference))
            )

            if not reference_equal:
                raise ValueError(
                    "Shared-case input pixels differ from the earlier gallery"
                )

    overlay = np.rint(np.clip(photo, 0, 1) * 255).astype(np.uint8)
    scores = np.zeros(photo.shape[:2], dtype=np.float32)

    if len(evidence.page_points):
        contour = np.rint(evidence.page_points).astype(np.int32)
        cv2.polylines(overlay, [contour], True, (255, 150, 0), 1, cv2.LINE_AA)

    for point in evidence.shadow_points:
        center = tuple(np.rint(point).astype(int))
        cv2.circle(overlay, center, 2, (20, 140, 255), -1, cv2.LINE_AA)

    for (page_index, shadow_index), score in zip(
        evidence.selected_pairs, evidence.selected_scores, strict=True
    ):
        page = tuple(np.rint(evidence.page_points[page_index]).astype(int))
        shadow = tuple(np.rint(evidence.shadow_points[shadow_index]).astype(int))
        cv2.line(overlay, page, shadow, (30, 230, 50), 1, cv2.LINE_AA)
        cv2.circle(overlay, page, 2, (255, 30, 30), -1, cv2.LINE_AA)
        cv2.circle(scores, page, 3, float(score), -1)

    color_scores = np.stack(
        (scores, np.zeros_like(scores), np.zeros_like(scores)), axis=-1
    )
    write_rgb(output / f"{identifier}-selected-shadow-candidates.png", overlay)
    write_rgb(output / f"{identifier}-actual-score-locations.png", color_scores)
    np.savez_compressed(
        output / f"{identifier}-evidence.npz",
        page_points=evidence.page_points,
        shadow_edge_points=evidence.shadow_points,
        shadow_edge_scores=evidence.shadow_scores,
        pair_hypotheses=evidence.candidate_pairs,
        selected_pairs=evidence.selected_pairs,
        selected_scores=evidence.selected_scores,
        projected_light=(
            np.array([])
            if evidence.projected_light is None
            else evidence.projected_light
        ),
        profile_contrast=evidence.profile_contrast,
        profile_supported=evidence.profile_supported,
    )
    return {
        "native_hw": list(photo.shape[:2]),
        "image_resizing_for_export": False,
        "input_pixels_identical_to_earlier_gallery": reference_equal,
        "files": {
            path.name: file_hash(path)
            for path in sorted(output.glob(f"{identifier}-*"))
        },
        "display_legend": {
            "orange": "detected page contour",
            "blue": "detected outer shadow-band edge",
            "red": "selected page point",
            "green": "unverified candidate shadow association",
        },
    }


def screen(
    manifest, native_rgb_root, output, *, reference_gallery=None, common_only=False
):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Native optical-cue screening requires a fresh output")

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("Optical-cue screening requires the fixed checked manifest")

    started = time.monotonic()
    pages = RGBPages(manifest, "validation")

    if len(pages) != 126:
        raise ValueError("The fixed development protocol requires 126 captures")

    output.mkdir(parents=True)
    records = []
    all_grid_distances = []
    examples = {}

    for index, entry in enumerate(pages.entries):
        if common_only and entry["id"] not in COMMON_IDS:
            continue

        photo, _, xy, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        input_hash = hashlib.sha256(np.ascontiguousarray(photo).tobytes()).hexdigest()
        evidence = cast_shadow_evidence(photo)
        diagnostic, grid_distance = post_inference_diagnostic(
            evidence, xy, photo.shape[:2]
        )
        all_grid_distances.append(grid_distance)
        records.append(
            {
                "id": entry["id"],
                "composition": composition,
                "input_array_sha256": input_hash,
                "rgb_inference": evidence.summary,
                "post_inference_diagnostic": diagnostic,
                "projected_light_homogeneous": (
                    None
                    if evidence.projected_light is None
                    else evidence.projected_light.tolist()
                ),
            }
        )

        if entry["id"] in COMMON_IDS:
            examples[entry["id"]] = save_example(
                output / "examples",
                entry["id"],
                photo,
                evidence,
                reference_gallery=reference_gallery,
            )

        write_json(output / "progress.json", {"captures_completed": len(records)})

    package = Path(__file__).resolve().parents[1]
    sources = (
        "evaluation/shadow_cue_probe.py",
        "geometry/cast_shadows.py",
        "data/native_rgb_data.py",
        "data/rgb_data.py",
        "data/io.py",
        "geometry/grid.py",
        "geometry/render.py",
        "geometry/resample.py",
    )
    statuses = [record["rgb_inference"]["status"] for record in records]
    coverage = np.array(
        [record["rgb_inference"]["boundary_candidate_fraction"] for record in records]
    )
    report = {
        "experiment": "RGB-only cast-shadow cue availability and geometry diagnostics",
        "qualifying_scanner_result": False,
        "complete_geometry_pipeline_implemented": False,
        "mapping_error_measured": False,
        "inference_input": "one ordinary unmarked RGB photograph only",
        "annotation_role": "post-selection boundary/cue-distance scores only",
        "shadow_correspondence_ground_truth_available": False,
        "light_ray_agreement_is_not_correspondence_accuracy": True,
        "manifest_sha256": file_hash(manifest),
        "source_sha256": {name: file_hash(package / name) for name in sources},
        "captures": len(records),
        "fixed_complete_126": len(records) == 126,
        "captures_without_selected_associations": sum(
            status != "candidates" for status in statuses
        ),
        "page_not_found": statuses.count("page_not_found"),
        "all_captures_retained_in_cue_coverage": True,
        "summary": {
            "boundary_candidate_fraction": distribution(coverage),
            "nearest_selected_page_point_from_material_grid_source_px": distribution(
                np.concatenate(all_grid_distances)
            ),
        },
        "records": records,
        "examples": examples,
        "wall_seconds": time.monotonic() - started,
        "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--native-rgb-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-gallery", type=Path)
    parser.add_argument("--common-only", action="store_true")
    args = parser.parse_args()
    report = screen(**vars(args))
    print("REPORT", args.output / "report.json")
    print("CAPTURES", report["captures"])
    print("NO_ASSOCIATIONS", report["captures_without_selected_associations"])
    print("SUMMARY", report["summary"])


if __name__ == "__main__":
    main()
