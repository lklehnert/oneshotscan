"""Photometric scores for known registered RGB compositions."""

import numpy as np


METHODS = ("uncorrected", "corrected")


def compositing_reference(image, blank, valid, paper_white=0.97):
    """Cancel the author's encoded-RGB shading for a diagnostic reference."""
    if image.shape != blank.shape or valid.shape != image.shape[:2]:
        raise ValueError("Compositing reference needs registered RGB and HW validity")

    available = valid & (blank.min(axis=-1) > 0.08)
    available &= blank.max(axis=-1) < 0.995
    reference = np.clip(paper_white * image / np.maximum(blank, 1e-6), 0, 1)
    reference[~valid] = 1
    return reference.astype(np.float32), available


def pixel_metrics(image, reference, selected):
    difference = image.astype(float) - reference
    paper = selected & (reference.min(axis=-1) > 0.9)
    ink = selected & (reference.mean(axis=-1) < 0.7)
    pixels = int(selected.sum())
    luminance = image.mean(axis=-1)[paper]
    return {
        "pixels": pixels,
        "absolute_error_sum": float(np.abs(difference[selected]).sum()),
        "squared_error_sum": float((difference[selected] ** 2).sum()),
        "mae": float(np.abs(difference[selected]).mean()) if pixels else None,
        "rmse": float(np.sqrt((difference[selected] ** 2).mean())) if pixels else None,
        "ink_pixels": int(ink.sum()),
        "ink_absolute_error_sum": float(np.abs(difference[ink]).sum()),
        "paper_pixels": int(paper.sum()),
        "paper_absolute_error_sum": float(np.abs(difference[paper]).sum()),
        "paper_brightness_std": float(luminance.std()) if len(luminance) else None,
    }


def summarize(records, *, methods=METHODS):
    summary = {}

    for method in methods:
        measured = [
            record["methods"][method] for record in records if record["status"] == "ok"
        ]
        pixels = sum(item["pixels"] for item in measured)
        absolute = sum(item["absolute_error_sum"] for item in measured)
        squared = sum(item["squared_error_sum"] for item in measured)
        result = {
            "accepted_photometric_captures": len(measured),
            "pooled_mae": absolute / (3 * pixels) if pixels else None,
            "pooled_rmse": float(np.sqrt(squared / (3 * pixels))) if pixels else None,
            "scored_pixels": pixels,
        }

        for region in ("ink", "paper"):
            count = sum(item[region + "_pixels"] for item in measured)
            error = sum(item[region + "_absolute_error_sum"] for item in measured)
            result[region + "_mae"] = error / (3 * count) if count else None

        comparisons = [item["ocr"] for item in measured if "ocr" in item]

        if comparisons:
            characters = sum(item["reference_codepoints"] for item in comparisons)
            edits = sum(item["edit_distance"] for item in comparisons)
            result["ocr_reference_disagreement"] = {
                "captures": len(comparisons),
                "reference_codepoints": characters,
                "edit_distance": edits,
                "pooled_fraction": edits / characters if characters else None,
                "empty_reference_captures": sum(
                    not item["reference_codepoints"] for item in comparisons
                ),
                "scope": (
                    "accepted scans only; OCR reference outputs, "
                    "not human transcripts or official CER"
                ),
            }

        summary[method] = result

    return summary
