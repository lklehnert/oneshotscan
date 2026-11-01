"""Posthoc composition-reference checks at frozen RGB-selected locations."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash, safe_path
from oneshotscan.geometry.chromatic_illumination import color_rank, srgb_to_linear


def patch_medians(image, locations, radius):
    image = np.asarray(image)
    locations = np.asarray(locations, dtype=float)

    if image.ndim != 3 or image.shape[-1] != 3 or not np.isfinite(image).all():
        raise ValueError("Reference images need finite RGB channels")

    if locations.ndim != 2 or locations.shape[-1] != 2:
        raise ValueError("Patch locations need shape (N, 2)")

    if (
        not np.isfinite(locations).all()
        or not np.equal(locations, np.rint(locations)).all()
    ):
        raise ValueError("Frozen patch centers must be finite integer pixels")

    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 1:
        raise ValueError("The patch radius must be a positive integer")

    height, width = image.shape[:2]
    points = np.rint(locations).astype(int)

    if len(points) and (
        (points[:, 0] < radius).any()
        or (points[:, 1] < radius).any()
        or (points[:, 0] >= width - radius).any()
        or (points[:, 1] >= height - radius).any()
    ):
        raise ValueError("A frozen patch extends beyond the image")

    medians = [
        np.median(
            image[y - radius : y + radius + 1, x - radius : x + radius + 1], axis=(0, 1)
        )
        for x, y in points
    ]
    return np.asarray(medians, dtype=float).reshape(-1, 3)


def compare_reference(photo, reference, locations, recorded_colors, *, radius):
    """Reference fields are used here only after RGB selection has finished."""
    replayed = patch_medians(photo, locations, radius)
    recorded_colors = np.asarray(recorded_colors, dtype=float)

    if (
        recorded_colors.shape != replayed.shape
        or not np.isfinite(recorded_colors).all()
    ):
        raise ValueError("Recorded colors must match the frozen observations")

    if not np.allclose(replayed, recorded_colors, rtol=0, atol=1e-7):
        raise ValueError("Frozen RGB observations do not replay from these pixels")

    illumination = np.asarray(reference["illumination_rgb"])
    target = np.asarray(reference["target_rgb"])
    support = np.asarray(reference["support"], dtype=bool)

    if illumination.shape != photo.shape or target.shape != photo.shape:
        raise ValueError("The composition references must share the native image frame")

    if support.shape != photo.shape[:2]:
        raise ValueError("Reference support must share the native image frame")

    illumination_samples = patch_medians(illumination, locations, radius)
    target_samples = patch_medians(target, locations, radius)
    full_support = np.asarray(
        [
            support[y - radius : y + radius + 1, x - radius : x + radius + 1].all()
            for x, y in np.rint(locations).astype(int)
        ],
        dtype=bool,
    )
    report = {
        "selected_patches": len(replayed),
        "fully_supported_patches": int(full_support.sum()),
        "unsupported_patches": int((~full_support).sum()),
        "observation_replay_max_abs": float(
            np.max(np.abs(replayed - recorded_colors), initial=0)
        ),
        "status": "insufficient_supported_patches",
        "rank": {},
    }

    if full_support.sum() < 8:
        return report

    groups = {
        "observed_rgb": replayed[full_support],
        "composition_illumination_rgb": illumination_samples[full_support],
        "composition_target_rgb": target_samples[full_support],
    }
    report["status"] = "measured"
    report["rank"] = {name: color_rank(colors) for name, colors in groups.items()}
    report["linear_rank"] = {}
    report["outside_srgb_unit_range_patches"] = {}

    for name, colors in groups.items():
        in_range = ((colors >= 0) & (colors <= 1)).all(axis=-1)
        report["outside_srgb_unit_range_patches"][name] = int((~in_range).sum())

        if in_range.sum() >= 8:
            report["linear_rank"][name] = color_rank(srgb_to_linear(colors[in_range]))

    return report


def summarize(records):
    measured = [record for record in records if record["status"] == "measured"]
    result = {
        "captures": len(records),
        "measured_captures": len(measured),
        "insufficient_supported_captures": len(records) - len(measured),
        "selected_patches": sum(record["selected_patches"] for record in records),
        "fully_supported_patches": sum(
            record["fully_supported_patches"] for record in records
        ),
        "unsupported_patches": sum(record["unsupported_patches"] for record in records),
        "encoded_rank": {},
    }

    if not measured:
        return result

    for name in measured[0]["rank"]:
        ranks = [record["rank"][name] for record in measured]
        relative = np.array([rank["relative_singular_values"] for rank in ranks])
        residual = np.array(
            [rank["best_affine_rank_one_residual_rms_per_channel"] for rank in ranks]
        )
        result["encoded_rank"][name] = {
            "median_relative_singular_values": np.median(relative, axis=0).tolist(),
            "p95_relative_singular_values": np.quantile(
                relative, 0.95, axis=0
            ).tolist(),
            "median_rank_one_residual_rms": float(np.median(residual)),
            "p95_rank_one_residual_rms": float(np.quantile(residual, 0.95)),
        }

    return result


def audit(screen_report, manifest, native_rgb_root, output):
    screen_path = Path(screen_report)
    screen_payload = json.loads(screen_path.read_text())
    output = Path(output)

    if output.exists():
        raise FileExistsError("The reference audit requires a fresh output directory")

    if file_hash(manifest) != screen_payload["manifest_sha256"]:
        raise ValueError("The audit manifest differs from the RGB screen")

    pages = RGBPages(manifest, "validation", seed=29)
    original = {record["id"]: record for record in screen_payload["records"]}

    if len(original) != 126 or set(original) != {
        entry["id"] for entry in pages.entries
    }:
        raise ValueError("The reference audit requires exactly the fixed126 RGB screen")

    output.mkdir(parents=True)
    records = []
    started = time.perf_counter()

    with (output / "records.jsonl").open("x") as stream:
        for index, entry in enumerate(pages.entries):
            frozen = original[entry["id"]]
            observations = safe_path(screen_path.parent, frozen["observations"]["path"])

            if file_hash(observations) != frozen["observations"]["sha256"]:
                raise ValueError("A frozen observation file changed")

            photo, _, _, reference, composition = native_validation_composition(
                pages,
                index,
                native_rgb_root,
                isotropic_augmentation=True,
                return_reference=True,
            )
            photo_hash = hashlib.sha256(photo.tobytes()).hexdigest()

            if photo_hash != frozen["input_rgb_float_sha256"]:
                raise ValueError(
                    "The audit did not reconstruct the frozen RGB photograph"
                )

            if composition != frozen["composition"]:
                raise ValueError(
                    "Native composition provenance differs from the RGB screen"
                )

            with np.load(observations, allow_pickle=False) as arrays:
                measured = compare_reference(
                    photo,
                    reference,
                    arrays["source_xy"],
                    arrays["encoded_rgb"],
                    radius=frozen["selection"]["settings"]["patch_radius"],
                )

            record = dict(id=entry["id"], input_rgb_float_sha256=photo_hash, **measured)
            records.append(record)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()

    report = {
        "schema": "oneshotscan-chromatic-reference-audit-v1",
        "scope": "posthoc reference comparison at the completed RGB screen's exact patches",
        "qualifies_scanner_accuracy": False,
        "reference_supplied_to_rgb_selector": False,
        "reference_role": "composition diagnostic only; absent from inference",
        "physical_albedo_or_identified_light_reference": False,
        "screen_report": str(screen_path.resolve()),
        "screen_report_sha256": file_hash(screen_path),
        "manifest_sha256": file_hash(manifest),
        "audit_source_sha256": file_hash(__file__),
        "summary": summarize(records),
        "records": records,
        "wall_seconds": time.perf_counter() - started,
        "limitations": [
            "Composition illumination is the exposed blank RGB divisor, not calibrated lighting.",
            "The target contains printed colors and an additive blank contribution.",
            "Color rank does not recover normals or establish observable geometry.",
            "Unsupported selected patches remain counted; ranks use fully supported patches.",
        ],
    }

    with (output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

    print("SUMMARY", json.dumps(report["summary"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-report", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
