"""Annotation-assisted falsification of a new non-ML texture objective."""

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
from oneshotscan.geometry.texture_regularity import (
    compare_fixed_texture_support,
    texture_regularity,
)


COMMON_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
FIXED_MANIFEST_SHA256 = (
    "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
)


def oracle_rectification(photo, annotation_xy, xyz, *, long_edge=1000):
    """Use labels only for this loss-screening experiment, never scanner input."""
    corners = annotation_xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    reference = np.rot90(annotation_xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    aspect = float(width / height)
    output_hw = (
        (long_edge, max(64, round(long_edge * aspect)))
        if aspect <= 1
        else (max(64, round(long_edge / aspect)), long_edge)
    )
    uv = unit_lattice(output_hw)
    mapping = sample_grid(reference, uv)
    image = sample_photo(photo, mapping)
    return image, mapping, uv


def sample_photo(photo, mapping):
    upper = np.asarray(photo.shape[1::-1]) - 1

    if not np.isfinite(mapping).all() or (mapping < 0).any() or (mapping > upper).any():
        raise ValueError("A texture candidate lost source-frame support")

    return cv2.remap(
        photo,
        mapping[..., 0].astype(np.float32),
        mapping[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )


def deformation_directions(uv):
    u, v = uv[..., 0], uv[..., 1]
    envelope = np.sin(np.pi * u) * np.sin(np.pi * v)
    zero = np.zeros_like(envelope)
    fields = {
        "horizontal_bulge": np.stack((envelope, zero), axis=-1),
        "vertical_bulge": np.stack((zero, envelope), axis=-1),
        "alternating_shear": np.stack(
            (np.sin(2 * np.pi * v) * envelope, zero), axis=-1
        ),
    }

    for field in fields.values():
        field[[0, -1]] = 0
        field[:, [0, -1]] = 0
        field /= np.linalg.norm(field, axis=-1).max()

    return fields


def screen_capture(photo, annotation_xy, xyz):
    rectified, mapping, uv = oracle_rectification(photo, annotation_xy, xyz)
    reference = texture_regularity(rectified)
    comparisons = []
    best_wrong = None
    best_delta = 0.0

    for name, direction in deformation_directions(uv).items():
        for amplitude in (0.5, 2.0, 8.0, 32.0):
            for sign in (-1, 1):
                delta = direction * amplitude * sign
                candidate_mapping = mapping + delta
                candidate_mapping[[0, -1]] = mapping[[0, -1]]
                candidate_mapping[:, [0, -1]] = mapping[:, [0, -1]]

                try:
                    candidate = sample_photo(photo, candidate_mapping)
                    statistics = texture_regularity(
                        candidate, centers=reference["centers_xy"]
                    )
                    comparison = compare_fixed_texture_support(reference, statistics)
                except ValueError as error:
                    comparisons.append(
                        {
                            "mode": name,
                            "amplitude_source_px": amplitude,
                            "sign": sign,
                            "status": "unsupported",
                            "reason": str(error),
                        }
                    )
                    continue

                comparison.update(
                    {
                        "mode": name,
                        "amplitude_source_px": amplitude,
                        "sign": sign,
                        "status": "ok",
                        "known_mapping_error_source_px": distribution(
                            np.linalg.norm(delta, axis=-1).ravel()
                        ),
                        "boundary_preserved_exactly": bool(
                            np.array_equal(candidate_mapping[[0, -1]], mapping[[0, -1]])
                            and np.array_equal(
                                candidate_mapping[:, [0, -1]], mapping[:, [0, -1]]
                            )
                        ),
                    }
                )
                comparisons.append(comparison)

                if (
                    comparison["contrast_guard_passed"]
                    and comparison["rank_delta"] < best_delta
                ):
                    best_delta = comparison["rank_delta"]
                    best_wrong = candidate

    height, width = rectified.shape[:2]
    crop = rectified[height // 10 : -height // 10, width // 10 : -width // 10]
    controls = {
        "blur_sigma_1": cv2.GaussianBlur(rectified, (0, 0), 1.0),
        "blur_sigma_3": cv2.GaussianBlur(rectified, (0, 0), 3.0),
        "contrast_halved": 0.5 * rectified + 0.25,
        "crop_then_resize": cv2.resize(crop, (width, height)),
        "blank": np.full_like(rectified, 0.9),
    }
    control_results = {}

    for name, image in controls.items():
        try:
            statistics = texture_regularity(image, centers=reference["centers_xy"])
            control_results[name] = compare_fixed_texture_support(reference, statistics)
        except ValueError as error:
            control_results[name] = {"reason": str(error)}

    return (
        {
            "reference_active_patch_fraction": reference["supported_fraction"],
            "comparisons": comparisons,
            "degeneracy_controls": control_results,
        },
        rectified,
        best_wrong,
    )


def summarize(records):
    grouped = defaultdict(list)

    for record in records:
        if record["status"] != "ok":
            continue

        for comparison in record["comparisons"]:
            if comparison["status"] == "ok" and comparison["contrast_guard_passed"]:
                grouped[comparison["amplitude_source_px"]].append(comparison)

    summaries = {}

    for amplitude, comparisons in grouped.items():
        rank = np.asarray([case["rank_delta"] for case in comparisons])
        coherence = np.asarray([case["coherence_delta"] for case in comparisons])
        summaries[str(amplitude)] = {
            "supported_perturbations": len(comparisons),
            "correct_map_preferred_by_rank_fraction": float((rank > 0).mean()),
            "correct_map_preferred_by_coherence_fraction": float(
                (coherence < 0).mean()
            ),
            "rank_delta": distribution(rank),
            "coherence_delta": distribution(coherence),
        }

    return summaries


def run_screen(manifest, native_rgb_root, output, *, all_captures=False):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Texture screening needs a new output directory")

    if file_hash(manifest) != FIXED_MANIFEST_SHA256:
        raise ValueError("Screening requires the fixed expanded provenance manifest")

    source_paths = (
        Path(__file__),
        Path(__file__).parents[1] / "geometry/texture_regularity.py",
    )
    source_hashes = {str(path): file_hash(path) for path in source_paths}
    started = time.monotonic()
    pages = RGBPages(manifest, "validation")
    indices = [
        index
        for index, entry in enumerate(pages.entries)
        if all_captures or entry["id"] in COMMON_IDS
    ]

    if len(pages) != 126 or (not all_captures and len(indices) != 3):
        raise ValueError("The fixed native screening split is incomplete")

    output.mkdir()
    records = []
    cv2.setNumThreads(1)

    for index in indices:
        entry = pages.entries[index]
        photo, _, xy, composition = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        record = {"id": entry["id"], "composition": composition, "status": "ok"}

        try:
            statistics, rectified, best_wrong = screen_capture(
                photo, xy, pages.samples[index]["xyz"]
            )
            record.update(statistics)

            if entry["id"] in COMMON_IDS:
                case = output / entry["id"]
                case.mkdir()
                write_rgb(case / "input.png", photo)
                write_rgb(case / "oracle-rectification.png", rectified)

                if best_wrong is not None:
                    write_rgb(case / "lower-rank-wrong-rectification.png", best_wrong)

        except ValueError as error:
            record.update(status="unsupported", reason=str(error))

        records.append(record)

    if any(file_hash(path) != digest for path, digest in source_hashes.items()):
        raise RuntimeError("Screening source changed during execution")

    report = {
        "experiment": "annotation-assisted native texture-objective falsification",
        "qualifying_scanner_result": False,
        "annotation_role": "ideal map/aspect only for a loss-screening diagnostic",
        "scanner_inference_implemented": False,
        "manifest_sha256": file_hash(manifest),
        "source_hashes": source_hashes,
        "captures": len(records),
        "unsupported_captures": sum(case["status"] != "ok" for case in records),
        "summary": summarize(records),
        "wall_seconds": time.monotonic() - started,
        "records": records,
    }
    write_json(output / "report.json", report)
    print("REPORT", output / "report.json", flush=True)
    print("REPORT_SHA256", file_hash(output / "report.json"), flush=True)
    print("SUMMARY", report["summary"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--native-rgb-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--all-captures", action="store_true")
    arguments = parser.parse_args()
    run_screen(
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
        all_captures=arguments.all_captures,
    )


if __name__ == "__main__":
    main()
