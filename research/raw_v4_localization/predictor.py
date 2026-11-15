"""Use pose normalization only when it repairs a large predicted page mismatch."""

import numpy as np

from oneshotscan.pipeline.raw_scan import check_grid
from research.raw_v4_boundary.geometry import mask_agreement
from research.raw_v4_geometry.predictor import GeometryControls


def select_localized(mask, anchor, candidate, pose_diagnostics):
    """No reference, filename, OCR result or benchmark category is accepted."""
    check_grid(anchor)
    before = mask_agreement(anchor, mask)
    diagnostics = {
        "localization_rescue_used": False,
        "anchor_mask_agreement": before,
        "predicted_mask_is_ground_truth": False,
        "reading_orientation_guaranteed": False,
        "metric_aspect_recovered": False,
        "pose": pose_diagnostics,
    }

    def fallback(reason):
        diagnostics["localization_fallback"] = reason
        return {"xy": np.asarray(anchor).copy(), "geometry_diagnostics": diagnostics}

    purity = before["sampled_paper_fraction"]
    coverage = before["predicted_paper_coverage"]
    if purity is None or coverage is None:
        return fallback("predicted paper agreement is undefined")

    if purity >= 0.9 and coverage >= 0.9:
        return fallback("no substantial predicted page-isolation failure")

    if (
        not pose_diagnostics.get("used")
        or pose_diagnostics.get("axis_departure_degrees", 0) < 10
    ):
        return fallback("no eligible off-axis pose candidate")

    if candidate is None:
        return fallback("pose candidate unavailable")

    try:
        check_grid(candidate)
        after = mask_agreement(candidate, mask)
    except ValueError as exc:
        return fallback(f"invalid pose candidate: {exc}")

    diagnostics["candidate_mask_agreement"] = after
    if (
        after["sampled_paper_fraction"] < 0.98
        or after["predicted_paper_coverage"] < 0.95
    ):
        return fallback("candidate does not both isolate and cover predicted paper")

    if after["mask_footprint_iou"] < before["mask_footprint_iou"] + 0.05:
        return fallback(
            "candidate predicted-mask footprint gain is below5 percentage points"
        )

    if after["predicted_paper_coverage"] < coverage - 0.01:
        return fallback(
            "candidate loses more than1 percentage point of predicted paper"
        )

    diagnostics["localization_rescue_used"] = True
    return {"xy": np.asarray(candidate).copy(), "geometry_diagnostics": diagnostics}


class _CachedForeground:
    """The same original-photo mask for the two unchanged geometry analyses."""

    def __init__(self, mask):
        self.mask = np.asarray(mask).copy()

    def predict(self, photo):
        if photo.shape[:2] != self.mask.shape:
            raise ValueError("Cached original-photo mask has incompatible dimensions")

        return self.mask.copy()


class LocalizedGridPredictor:
    """Optional research pipeline; the historical default remains untouched."""

    def __init__(self, predictor, foreground):
        self.predictor = predictor
        self.foreground = foreground
        self.checkpoint_sha256 = predictor.checkpoint_sha256

    def predict_frame(self, photo):
        mask = self.foreground.predict(photo)
        controls = GeometryControls(self.predictor, _CachedForeground(mask))
        base = controls.framed.predict_frame(photo)
        anchor = base["xy"]
        before = mask_agreement(anchor, mask)
        purity = before["sampled_paper_fraction"]
        coverage = before["predicted_paper_coverage"]
        if purity is None or (purity >= 0.9 and coverage >= 0.9):
            return select_localized(
                mask, anchor, None, {"used": False, "inference_skipped": True}
            )

        try:
            oriented = controls.oriented(photo, anchor)
        except ValueError as exc:
            return select_localized(
                mask, anchor, None, {"used": False, "failure": str(exc)}
            )

        return select_localized(
            mask, anchor, oriented["xy"], oriented["geometry_diagnostics"]
        )
