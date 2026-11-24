"""Fuse measured paper lightness with a source-photo prior, not paper white."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from oneshotscan.lighting.illumination import normalize_illumination


def _ramp(value, low, high):
    fraction = np.clip((value - low) / (high - low), 0, 1)
    return fraction**2 * (3 - 2 * fraction)


def _lock_exposure(prior, update, confidence):
    """Redistribute existing mean log gain while preserving prior chroma."""
    floor = -prior.min(axis=-1)
    if update.shape != floor.shape or confidence.shape != floor.shape:
        raise ValueError("The update and confidence must be scalar scan fields")

    active = confidence > 0
    if not active.any():
        return np.zeros_like(update)

    values = update[active]
    weight = confidence[active]
    minimum = floor[active]
    offsets = values / weight

    # At the lower bracket all sample changes are nonnegative; at the upper
    # bracket they are nonpositive. One scalar offset restores the old mean.
    low, high = float(offsets.min()), float(offsets.max())
    for _ in range(16):
        offset = 0.5 * (low + high)
        total = np.maximum(values - offset * weight, minimum).sum(dtype=np.float64)
        if total > 0:
            low = offset
        else:
            high = offset

    return np.where(active, np.maximum(update - high * confidence, floor), 0)


def _gate_spatial(prior_luma, spatial, support):
    """Borrow spatial structure only when the prior sees some attenuation."""
    # A page with an essentially identity prior provides no corroboration.
    # Using a high quantile rather than a page maximum rejects isolated noise.
    strength = np.quantile(prior_luma[support], 0.92)
    page = _ramp(strength, 0.055, 0.30)

    # Let detected shadows support nearby narrow detail; permit weaker
    # corrections elsewhere so a crease need not appear in the coarse field.
    side = min(support.shape)
    radius = max(1, round(0.035 * side))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    neighborhood = cv2.dilate(np.where(support, prior_luma, 0), kernel)
    local = _ramp(neighborhood, 0.035, 0.22)
    confidence = page * (0.25 + 0.75 * local)

    # Removing excessive predicted gain cannot brighten ink or material.
    return np.where(spatial > 0, spatial * confidence, spatial)


def fuse_anchored(raw, support, prior, *, evidence=None):
    """Return detail-only, spatial, exposure-locked and corroborated arms.

    The upper envelope estimates local light differences, not absolute white.
    Anchor it on actual bright paper samples *after* prior correction. Absence
    of paper or disagreement in chroma falls back to the source-photo prior.
    Like other single-image methods, this cannot identify a gray print whose
    pattern is identical to a change of illumination.
    """
    if evidence is None:
        evidence = normalize_illumination(raw, support)

    names = ("anchored-detail", "anchored-spatial", "anchored-budget", "anchored-gated")
    output = dict.fromkeys(names, prior)
    samples = evidence.paper_support & support
    if samples.sum() < max(48, 0.10 * support.sum()):
        return output

    log_paper = np.log(np.maximum(evidence.illumination, 0.008))
    luma = log_paper.mean(axis=-1)
    chroma = log_paper - luma[..., None]
    prior_luma = prior.mean(axis=-1)

    # Select the exposure anchor on a bright and spatially represented part
    # of the unmodified page, rather than inferring that the paper is white.
    threshold = np.quantile(luma[samples], 0.84)
    bright = samples & (luma >= threshold)
    tone = np.median(chroma[bright], axis=0)
    color_distance = np.max(np.abs(chroma - tone), axis=-1)
    accepted = samples & (color_distance < 0.14)
    anchors = bright & accepted
    if anchors.sum() < max(32, 0.045 * support.sum()):
        return output

    reference = float(np.median(luma[anchors] + prior_luma[anchors]))
    # Propagate *measurements*, not the prior or its local shadows, through
    # thin ink. Limit propagation across graphics to a few envelope widths.
    distance, nearest = distance_transform_edt(~accepted, return_indices=True)
    window = evidence.diagnostics["window_px"]
    distance_weight = 1 - _ramp(distance, window, 3 * window)
    source = tuple(nearest)
    color_weight = 1 - _ramp(color_distance[source], 0.035, 0.14)
    confidence = np.float32(distance_weight * color_weight * support)
    observed = np.clip(reference - luma[source] - prior_luma, -0.65, 1.15)

    sigma = max(1.4, 0.025 * min(support.shape))
    mass = cv2.GaussianBlur(confidence, (0, 0), sigma)
    coarse = cv2.GaussianBlur(confidence * observed, (0, 0), sigma)
    coarse /= np.maximum(mass, 0.08)
    fine = np.clip(observed - coarse, -0.55, 0.75)

    # The narrow band does not need a new global exposure. Allow a broad
    # update only where the surrounding region also supplies paper evidence.
    detail = 0.86 * fine * confidence
    spatial = detail + 0.78 * coarse * confidence * _ramp(mass, 0.27, 0.76)
    budget = _lock_exposure(prior, spatial, confidence)
    gated = _gate_spatial(prior_luma, spatial, support)
    for name, update in zip(names, (detail, spatial, budget, gated), strict=True):
        output[name] = np.maximum(prior + update[..., None], 0).astype(np.float32)

    return output
