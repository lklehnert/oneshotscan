"""Post-inference photometric scoring of known ordinary-RGB compositions."""

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image, bilinear_samples


METHODS = ("uncorrected", "corrected")
REGIONS = (
    "all",
    "paper",
    "ink",
    "colored_ink",
    "shadow_paper",
    "shadow_boundary",
)
REFERENCE_SCOPE = (
    "known encoded-RGB composition at the predicted source map; "
    "physical albedo and human transcripts are unavailable"
)


def region_errors(image, target, regions):
    """Keep additive float64 errors so pooling weights pixels, not captures."""
    difference = image.astype(np.float64) - target.astype(np.float64)
    records = {}

    for name, selected in regions.items():
        errors = difference[selected]
        pixels = int(selected.sum())
        absolute = float(np.abs(errors).sum())
        squared = float(np.square(errors).sum())
        records[name] = {
            "pixels": pixels,
            "absolute_error_sum": absolute,
            "squared_error_sum": squared,
            "mae": absolute / (3 * pixels) if pixels else None,
            "rmse": float(np.sqrt(squared / (3 * pixels))) if pixels else None,
        }

    return records


def score_photo_photometry(uncorrected, corrected, scan_valid, backward, reference):
    """Compare both scans on the same fully supported reference pixels.

    A predicted map is used for both methods and the reference. Consequently
    these scores measure photometric changes conditional on that map, not
    rectification accuracy. Geometry has separate annotation-based metrics.
    Edge-clamped and partially masked bilinear footprints are excluded.
    """
    original = as_float_image(uncorrected)
    processed = as_float_image(corrected)
    scan_valid = np.asarray(scan_valid)

    if (
        original.ndim != 3
        or original.shape[-1] != 3
        or processed.shape != original.shape
        or scan_valid.dtype != np.bool_
        or scan_valid.shape != original.shape[:2]
        or backward.valid.shape != scan_valid.shape
    ):
        raise ValueError(
            "Photometric scoring needs registered RGB scans and HW validity"
        )

    target_source = as_float_image(reference["target_rgb"])
    illumination_source = np.asarray(reference["illumination_rgb"], dtype=float)
    support_source = np.asarray(reference["support"])

    if (
        target_source.ndim != 3
        or target_source.shape[-1] != 3
        or illumination_source.shape != target_source.shape
        or not np.isfinite(illumination_source).all()
        or np.any(illumination_source < 0)
        or support_source.shape != target_source.shape[:2]
        or support_source.dtype != np.bool_
    ):
        raise ValueError(
            "Composition references need RGB target/lighting and boolean support"
        )

    target, inside = bilinear_samples(target_source, backward.xy)
    illumination, _ = bilinear_samples(illumination_source, backward.xy)
    support, _ = bilinear_samples(support_source.astype(float), backward.xy)
    selected = scan_valid & backward.valid & inside & (support >= 1 - 1e-6)

    if backward.source_mask is not None:
        if backward.source_mask.shape != support_source.shape:
            raise ValueError("Source mask and composition reference dimensions differ")

        paper_taps, _ = bilinear_samples(
            backward.source_mask.astype(float), backward.xy
        )
        selected &= paper_taps >= 1 - 1e-6

    gray = illumination.mean(axis=-1)
    log_gray = np.log(np.maximum(gray, 0.01))
    dy = np.gradient(log_gray, axis=0) if gray.shape[0] > 1 else np.zeros_like(gray)
    dx = np.gradient(log_gray, axis=1) if gray.shape[1] > 1 else np.zeros_like(gray)
    edges = np.hypot(dx, dy) > 0.04
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    paper = selected & (target.min(axis=-1) > 0.85)
    regions = {
        "all": selected,
        "paper": paper,
        "ink": selected & (target.mean(axis=-1) < 0.7),
        "colored_ink": selected & (np.ptp(target, axis=-1) > 0.1),
        "shadow_paper": paper & (gray < 0.55),
        "shadow_boundary": selected & edges,
    }
    valid_pixels = int((scan_valid & backward.valid).sum())
    report = {
        "scope": REFERENCE_SCOPE,
        "geometry_accuracy_included": False,
        "valid_scan_pixels": valid_pixels,
        "scored_pixels": int(selected.sum()),
        "scored_valid_fraction": (
            float(selected.sum() / valid_pixels) if valid_pixels else None
        ),
        "support_policy": "all bilinear taps supported; edge-clamped/renormalized samples excluded",
        "methods": {
            "uncorrected": region_errors(original, target, regions),
            "corrected": region_errors(processed, target, regions),
        },
    }
    return report, target.astype(np.float32), selected


def summarize_photo_photometry(records):
    """Retain capture failures separately from conditional, pixel-pooled errors."""
    accepted = [record for record in records if record["status"] == "ok"]
    measured = [record["photometry"] for record in accepted if "photometry" in record]
    methods = {}

    for method in METHODS:
        methods[method] = {}

        for region in REGIONS:
            entries = [item["methods"][method][region] for item in measured]
            pixels = sum(item["pixels"] for item in entries)
            absolute = sum(item["absolute_error_sum"] for item in entries)
            squared = sum(item["squared_error_sum"] for item in entries)
            methods[method][region] = {
                "pixels": pixels,
                "absolute_error_sum": absolute,
                "squared_error_sum": squared,
                "mae": absolute / (3 * pixels) if pixels else None,
                "rmse": float(np.sqrt(squared / (3 * pixels))) if pixels else None,
            }

    return {
        "scope": REFERENCE_SCOPE,
        "captures": len(records),
        "accepted_scans": len(accepted),
        "rejected_scans": len(records) - len(accepted),
        "captures_with_reference": len(measured),
        "captures_with_scored_pixels": sum(
            item["scored_pixels"] > 0 for item in measured
        ),
        "accepted_without_reference": len(accepted) - len(measured),
        "error_denominator": "supported pixels of accepted scans; rejection counts reported separately",
        "valid_scan_pixels": sum(item["valid_scan_pixels"] for item in measured),
        "scored_pixels": sum(item["scored_pixels"] for item in measured),
        "methods": methods,
    }
