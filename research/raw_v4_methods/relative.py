"""Correct spatial attenuation towards an observed paper level, not white."""

import numpy as np

from oneshotscan.lighting.illumination import normalize_illumination
from research.raw_v4_methods.inference import apply_log_gain

RELATIVE_ARMS = ("relative-rgb", "relative-rgb-gated", "relative-neutral-gated")


def relative_fields(illumination, seeds, confidence):
    """Estimate nonnegative log gains relative to the bright paper plateau."""
    if not np.any(confidence):
        return {name: np.zeros_like(illumination) for name in RELATIVE_ARMS}

    measured = np.log(np.maximum(illumination, 0.003))
    anchor = np.percentile(measured[seeds], 90, axis=0).astype(np.float32)
    difference = anchor - measured
    mean_difference = difference.mean(axis=-1, keepdims=True)

    # Avoid correcting weak variation (e.g. texture and already-even pages).
    start, end = np.log(np.float32([1.12, 1.40]))
    t = np.clip((mean_difference - start) / (end - start), 0, 1)
    gate = t**2 * (3 - 2 * t)
    certainty = confidence[..., None]

    rgb = np.clip(difference, 0, np.log(4)) * certainty
    neutral = np.clip(mean_difference, 0, np.log(4)) * certainty
    return dict(zip(RELATIVE_ARMS, (rgb, rgb * gate, neutral * gate), strict=True))


def relative_variants(image, valid, paper=None, *, methods=RELATIVE_ARMS):
    support = valid if paper is None else valid & paper
    estimated = normalize_illumination(image, support)
    fields = relative_fields(
        estimated.illumination, estimated.paper_support, estimated.confidence
    )

    return {name: apply_log_gain(image, support, fields[name]) for name in methods}
