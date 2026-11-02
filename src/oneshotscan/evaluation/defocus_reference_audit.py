"""Measure blank-photo edge support at frozen RGB-selected blur locations.

The native benchmark adds printed texture digitally. Its blank-photo reference
can test whether a selected edge also has measurable contrast in the camera
image. This post-selection diagnostic supplies no scanner geometry.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.geometry.chromatic_defocus import EdgeBlurConfig, edge_spread_moments
from oneshotscan.geometry.resample import bilinear_samples


SOURCE_FILES = (
    "evaluation/defocus_reference_audit.py",
    "geometry/chromatic_defocus.py",
    "geometry/resample.py",
    "data/native_rgb_data.py",
)


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {name: file_hash(package / name) for name in SOURCE_FILES}


def sample_profiles(image, points, normals, offsets):
    """Replay the extractor's three tangential taps without clipping exposure."""
    image = np.asarray(image)
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    offsets = np.asarray(offsets, dtype=float)

    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or not np.isfinite(image).all()
        or points.ndim != 2
        or points.shape[-1] != 2
        or normals.shape != points.shape
        or offsets.ndim != 1
        or not np.isfinite(points).all()
        or not np.isfinite(normals).all()
        or not np.isfinite(offsets).all()
    ):
        raise ValueError("Finite RGB pixels and paired edge locations are required")

    if not np.allclose(np.linalg.norm(normals, axis=-1), 1, atol=1e-5):
        raise ValueError("Edge normals must have unit length")

    tangent = np.stack((-normals[:, 1], normals[:, 0]), axis=-1)
    locations = (
        points[:, None, None]
        + normals[:, None, None] * offsets[None, :, None, None]
        + tangent[:, None, None] * np.array([-0.75, 0, 0.75])[None, None, :, None]
    )
    colors, supported = bilinear_samples(image, locations.reshape(-1, 2))
    profiles = colors.reshape(len(points), len(offsets), 3, 3).mean(axis=2)
    supported = supported.reshape(len(points), len(offsets), 3).all(axis=(1, 2))
    return profiles, supported


def compare_profiles(observed, reference, offsets, *, configuration=EdgeBlurConfig()):
    """Keep out-of-range references explicit instead of clipping their widths."""
    observed = np.asarray(observed, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if observed.shape != reference.shape or observed.ndim != 3:
        raise ValueError("Observed and reference profiles must have identical shapes")

    measured = edge_spread_moments(observed, offsets, configuration=configuration)
    reference_in_range = (
        np.isfinite(reference).all(axis=(1, 2))
        & (reference >= 0).all(axis=(1, 2))
        & (reference <= 1).all(axis=(1, 2))
    )
    safe = np.where(reference_in_range[:, None, None], reference, 0)
    reference_measured = edge_spread_moments(safe, offsets, configuration=configuration)
    contrast = np.abs(reference[:, -3:].mean(axis=1) - reference[:, :3].mean(axis=1))
    contrast_supported = (contrast >= configuration.minimum_contrast).all(axis=1)
    reference_valid = reference_in_range & reference_measured["channel_valid"].all(
        axis=1
    )
    return {
        "observed_valid": measured["channel_valid"].all(axis=1),
        "observed_variance_source_px_squared": measured["variance_source_px_squared"],
        "reference_in_range": reference_in_range,
        "reference_contrast_supported": contrast_supported,
        "reference_valid_blur_profile": reference_valid,
        "reference_absolute_contrast": contrast,
    }


def audit(manifest, rgb_root, screen, output):
    manifest, screen, output = Path(manifest), Path(screen), Path(output)

    if output.exists():
        raise FileExistsError("The reference audit needs a fresh output directory")

    original = json.loads((screen / "report.json").read_text())

    if file_hash(manifest) != original["manifest_sha256"]:
        raise ValueError("The manifest differs from the completed optical screen")

    pages = RGBPages(manifest, "validation", seed=29)
    identifiers = [entry["id"] for entry in pages.entries]

    if [record["id"] for record in original["records"]] != identifiers:
        raise ValueError("The frozen screen must cover the full ordered capture set")

    configuration = EdgeBlurConfig(**original["configuration"])
    before = source_hashes()

    for name in ("geometry/chromatic_defocus.py", "data/native_rgb_data.py"):
        if before[name] != original["source_sha256"][name]:
            raise ValueError("The extraction or composition source changed")

    output.mkdir(parents=True)
    records = []
    totals = {
        "selected_edges": 0,
        "selected_edges_inside_annotated_page": 0,
        "reference_profiles_outside_rgb_range": 0,
        "reference_contrast_supported_edges": 0,
        "reference_valid_blur_profiles": 0,
        "page_reference_contrast_supported_edges": 0,
        "page_reference_valid_blur_profiles": 0,
    }

    with (output / "records.jsonl").open("x") as journal:
        for index, frozen in enumerate(original["records"]):
            photo, _, _, reference, _ = native_validation_composition(
                pages,
                index,
                rgb_root,
                isotropic_augmentation=True,
                return_reference=True,
            )
            digest = hashlib.sha256(photo.tobytes()).hexdigest()

            if digest != frozen["input_rgb_float_sha256"]:
                raise ValueError("The composed RGB pixels changed since edge selection")

            archive_record = frozen.get("optical_archive")
            counts = dict.fromkeys(totals, 0)

            if archive_record is not None:
                relative = Path(archive_record["path"])

                if relative.name != str(relative):
                    raise ValueError("Frozen optical archives must have local names")

                archive = screen / relative

                if file_hash(archive) != archive_record["sha256"]:
                    raise ValueError("The frozen optical edge archive changed")

                with np.load(archive, allow_pickle=False) as data:
                    points = data["points_source_px"]
                    normals = data["normal_source_axes"]
                    offsets = data["profile_offsets_source_px"]
                    expected_variance = data["variance_source_px_squared"]
                    page_support = (
                        data["annotation_support"]
                        if len(points)
                        else np.zeros(0, dtype=bool)
                    )

                observed, observed_support = sample_profiles(
                    photo, points, normals, offsets
                )
                blank, blank_support = sample_profiles(
                    reference["illumination_rgb"], points, normals, offsets
                )
                measured = compare_profiles(
                    observed, blank, offsets, configuration=configuration
                )

                if not observed_support.all() or not blank_support.all():
                    raise ValueError("A frozen profile lost image sampling support")

                if not measured["observed_valid"].all() or not np.allclose(
                    measured["observed_variance_source_px_squared"],
                    expected_variance,
                    atol=1e-6,
                    rtol=1e-6,
                ):
                    raise ValueError(
                        "Replayed edge profiles differ from the frozen screen"
                    )

                contrast = measured["reference_contrast_supported"]
                valid = measured["reference_valid_blur_profile"]
                counts.update(
                    selected_edges=len(points),
                    selected_edges_inside_annotated_page=int(page_support.sum()),
                    reference_profiles_outside_rgb_range=int(
                        (~measured["reference_in_range"]).sum()
                    ),
                    reference_contrast_supported_edges=int(contrast.sum()),
                    reference_valid_blur_profiles=int(valid.sum()),
                    page_reference_contrast_supported_edges=int(
                        (contrast & page_support).sum()
                    ),
                    page_reference_valid_blur_profiles=int(
                        (valid & page_support).sum()
                    ),
                )

            record = {"id": frozen["id"], "input_rgb_float_sha256": digest, **counts}
            records.append(record)
            journal.write(json.dumps(record) + "\n")
            journal.flush()

            for name, count in counts.items():
                totals[name] += count

    if source_hashes() != before:
        raise ValueError("The audit implementation changed during execution")

    report = {
        "schema": "oneshotscan-defocus-reference-audit-v1",
        "scope": "blank-photo support at frozen RGB-selected optical edges",
        "qualifies_scanner_accuracy": False,
        "selection_role": "reuse completed screen locations; no reselection",
        "annotation_role": "count material-page support after RGB edge selection",
        "reference_role": "post-selection blank-photo diagnostic only",
        "image_formation": "digital texture multiplication after blank-photo capture",
        "optical_signal_limit": "synthetic printed edges do not undergo the capture lens",
        "screen_report_sha256": file_hash(screen / "report.json"),
        "manifest_sha256": file_hash(manifest),
        "source_sha256": before,
        "summary": {"captures": len(records), **totals},
        "records": records,
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", path, file_hash(path))
    print("SUMMARY", json.dumps(report["summary"], sort_keys=True))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--screen", required=True)
    parser.add_argument("--output", required=True)
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
