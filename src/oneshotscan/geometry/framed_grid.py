"""UVDoc with optional learned foreground framing and four-view consensus."""

import numpy as np

from oneshotscan.geometry.equivariant_grid import consensus, transformed_predictions


def mask_box(mask, padding=0.05):
    """Axis-aligned mask extent with context; no annotation/perspective prewarp."""
    h, w = mask.shape
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        return (0, 0, w, h), "empty predicted mask; full-frame fallback"
    left, right = int(columns.min()), int(columns.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    margin = round(padding * max(right - left, bottom - top))
    return (
        max(0, left - margin),
        max(0, top - margin),
        min(w, right + margin),
        min(h, bottom + margin),
    ), "learned foreground plus5% context"


def conservative_box(box, source_hw, *, retained_axis=0.8):
    """Skip small framing changes; this is a fixed policy, not confidence."""
    h, w = source_hw
    left, top, right, bottom = box
    if (right - left) / w >= retained_axis and (bottom - top) / h >= retained_axis:
        return (0, 0, w, h), False
    return box, True


def localization_iou(xy, mask):
    """Bounding-box agreement between TWO predictions, never ground truth."""
    if not np.any(mask) or not np.isfinite(xy).all():
        return 0.0
    left, top, right, bottom = mask_box(mask, padding=0)[0]
    first = np.r_[xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0) + 1]
    second = np.array([left, top, right, bottom], dtype=float)
    overlap = np.maximum(
        0, np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2])
    )
    intersection = np.prod(overlap)
    union = (
        np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2]) - intersection
    )
    return float(intersection / union) if union > 0 else 0.0


class FramedGridPredictor:
    """Compose all geometry into original pixels; final RGB is never transformed."""

    def __init__(
        self,
        predictor,
        *,
        foreground=None,
        multiple_views=True,
        conservative=False,
        safe_fallback=False,
        localization_gate=False,
    ):
        self.predictor = predictor
        self.foreground = foreground
        self.multiple_views = multiple_views
        self.conservative = conservative
        self.safe_fallback = safe_fallback
        self.localization_gate = localization_gate
        if localization_gate and foreground is None:
            raise ValueError("Localization agreement requires a foreground predictor")
        self.checkpoint_sha256 = predictor.checkpoint_sha256
        self.backend = (
            "uvdoc-framed-consensus-v2"
            if foreground is not None
            else "uvdoc-consensus-v2"
        )
        if localization_gate:
            self.backend = "uvdoc-localization-consensus-v2"

    def predict_frame(self, photo):
        h, w = photo.shape[:2]
        box, reason = (0, 0, w, h), "no learned framing"
        mask, anchor, overlap = None, None, None
        if self.foreground is not None:
            mask = self.foreground.predict(photo) > 0
            box, reason = mask_box(mask)
            if self.conservative:
                box, used = conservative_box(box, (h, w))
                if not used:
                    reason = "mask box retains >=80% on both axes; full-frame policy"
            if self.localization_gate:
                anchor = self.predictor.predict_frame(photo)["xy"]
                overlap = localization_iou(anchor, mask)
                if overlap >= 0.75:
                    box = (0, 0, w, h)
                    reason = "predicted sheet/mask bbox IoU >=0.75; retain full frame"
                else:
                    reason = "predicted sheet/mask bbox IoU <0.75; learned reframing"
        left, top, right, bottom = box
        analysis = photo[top:bottom, left:right]
        fallback = None
        if self.multiple_views:
            try:
                grids, records = transformed_predictions(
                    self.predictor,
                    analysis,
                    quarter_turns=False,
                    anchor=anchor if box == (0, 0, w, h) else None,
                )
            except ValueError:
                if not self.safe_fallback or box == (0, 0, w, h):
                    raise
                # A bad cropped anchor must not become a silent accepted map.
                # Retry full-frame inference, still subject to the same checks.
                left, top, right, bottom = box = (0, 0, w, h)
                grids, records = transformed_predictions(
                    self.predictor,
                    photo,
                    quarter_turns=False,
                    anchor=anchor,
                )
                fallback = "invalid cropped anchor; retried full frame"
            try:
                xy = consensus(grids, list(grids))
            except ValueError:
                if not self.safe_fallback:
                    raise
                xy = grids["r0"]  # transformed_predictions already checked it
                fallback = (
                    fallback + "; " if fallback else ""
                ) + "invalid consensus; single-view anchor"
        else:
            xy = self.predictor.predict_frame(analysis)["xy"]
            records = {}
        return {
            "xy": xy + [left, top],
            "geometry_diagnostics": {
                "analysis_mask_box_xyxy": list(box),
                "analysis_mask_box_reason": reason,
                "views": 4 if self.multiple_views else 1,
                "view_disagreement": records,
                "mask_checkpoint_sha256": getattr(
                    self.foreground, "checkpoint_sha256", None
                ),
                "foreground_fraction": None if mask is None else float(mask.mean()),
                "conservative_framing": self.conservative,
                "localization_gate": self.localization_gate,
                "predicted_localization_bbox_iou": overlap,
                "fallback": fallback,
            },
        }
