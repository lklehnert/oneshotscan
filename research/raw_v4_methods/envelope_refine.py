"""Refine a low-resolution light estimate against observed paper samples."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import normalize_illumination, srgb_to_linear


def _blur(values, sigma):
    return cv2.GaussianBlur(values, (0, 0), sigma)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _local_update(prior, observed, reliability, sigma):
    """Regress the residual locally against the predicted shadow strength.

    A constant local update alone would blur a hard fold. Conditioning on the
    prior keeps opposite sides of a predicted fold from sharing the same offset.
    The slope is regularized so that small variations cannot become large edges.
    """
    guide = prior.mean(axis=-1)
    mass = _blur(reliability, sigma)
    denominator = np.maximum(mass, 0.025)

    def moments(values):
        weight = reliability if values.ndim == 2 else reliability[..., None]
        normalizer = denominator if values.ndim == 2 else denominator[..., None]
        return _blur(weight * values, sigma) / normalizer

    center = moments(guide)
    spread = np.maximum(moments(guide**2) - center**2, 0)
    mean = moments(observed)
    covariance = moments(guide[..., None] * observed) - center[..., None] * mean
    slope = np.clip(covariance / (spread[..., None] + 0.02), -0.6, 0.6)
    delta = mean + slope * (guide - center)[..., None]
    return delta * _smoothstep(mass / 0.23)[..., None]


def refine_envelope(raw, support, prior, *, paper_evidence=None):
    """Return relative, detail-assisted, and explicitly white-anchored fields.

    The white arm is an output convention for known uniform light paper, not
    evidence for absolute reflectance. No variant changes geometry or texture.
    """
    if prior.shape != raw.shape or support.shape != raw.shape[:2]:
        raise ValueError("Raw RGB, log gain and support must share the scan raster")

    prior = np.where(support[..., None], prior, 0)
    variants = {name: prior.copy() for name in ("envelope", "detail", "white-paper")}
    if not support.any():
        return variants

    evidence = (
        paper_evidence
        if paper_evidence is not None
        else normalize_illumination(raw, support)
    )
    samples = evidence.paper_support & support
    if samples.sum() < max(32, 0.08 * support.sum()):
        return variants

    log_paper = np.log(np.maximum(evidence.illumination, 0.003))
    lightness = log_paper.mean(axis=-1)
    unshadowed = samples & (prior.mean(axis=-1) < 0.10)
    if unshadowed.sum() < 0.15 * samples.sum():
        unshadowed = samples

    level = float(np.quantile(lightness[unshadowed], 0.85))
    plateau = unshadowed & np.isfinite(lightness) & (np.abs(lightness - level) < 0.16)
    if plateau.sum() < 12:
        return variants

    anchor = np.median(log_paper[plateau], axis=0)
    target = anchor - log_paper
    residual = target - prior

    # Chromatic changes and extreme deficits are not reliable scalar-light
    # observations. A dark printed block should not be its own anchor.
    scalar = residual.mean(axis=-1)
    chroma = np.max(np.abs(residual - scalar[..., None]), axis=-1)
    reliability = samples * _smoothstep((0.27 - chroma) / 0.18)
    reliability *= _smoothstep((0.85 - np.abs(scalar)) / 0.45)
    sigma = max(1.4, 0.021 * min(support.shape))
    delta = _local_update(prior, np.clip(residual, -0.55, 0.55), reliability, sigma)

    # Increase a gain only when there's independent prior support for shadow.
    # Leave weakly visible changes to the unrefined predictor on clean regions.
    prior_strength = _smoothstep((prior.mean(axis=-1) - 0.035) / 0.20)
    signed = np.minimum(delta, 0) + np.maximum(delta, 0) * prior_strength[..., None]
    relative = np.maximum(prior + signed, 0)
    variants["envelope"] = relative

    # At a narrower scale, follow observed paper across an already predicted
    # light variation. This can sharpen folds or recover ridge depth; it does
    # not chase every dark pixel (ink), nor invent another crease location.
    smooth_target = _blur(target, 0.55 * sigma)
    smooth_prior = _blur(prior, sigma)
    edge = np.abs((prior - smooth_prior).mean(axis=-1))
    edge_support = _smoothstep((edge - 0.023) / 0.11) * reliability
    detail = 0.65 * np.clip(smooth_target - relative, -0.35, 0.35)
    variants["detail"] = np.maximum(relative + detail * edge_support[..., None], 0)

    white = float(srgb_to_linear(np.full((1, 1), 0.97, np.float32))[0, 0])
    white_offset = np.clip(np.log(white) - anchor, 0, np.log(4))
    variants["white-paper"] = variants["detail"] + white_offset

    return {
        name: np.where(support[..., None], field, 0).astype(np.float32)
        for name, field in variants.items()
    }
