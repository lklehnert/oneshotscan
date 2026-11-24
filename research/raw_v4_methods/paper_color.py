"""Separate paper chroma from log exposure, with no RGB synthesis."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_illumination,
    srgb_to_linear,
)
from research.raw_v4_methods.intrinsic import FieldResult


def paper_log_rgb(raw, support, evidence):
    """Estimate light from joint RGB samples, retaining edges of the envelope."""
    measured = np.log(np.maximum(srgb_to_linear(raw), 0.008))
    guide = np.log(np.maximum(evidence.illumination, 0.008)).mean(axis=-1)
    seeds = evidence.paper_support & support
    if seeds.sum() < max(32, 0.04 * support.sum()):
        return None

    nearest = distance_transform_edt(
        ~seeds, return_distances=False, return_indices=True
    )
    sample = measured[tuple(nearest)]
    sigma = max(1, 0.012 * min(support.shape))
    weight = np.float32(seeds)
    mass = cv2.GaussianBlur(weight, (0, 0), sigma)
    local = cv2.GaussianBlur(measured * weight[..., None], (0, 0), sigma)
    local /= np.maximum(mass[..., None], 0.03)

    # Do not blur together colors measured on opposite sides of an abrupt
    # shadow. Where the observed luminance is stable, averaging suppresses
    # sample noise and small inaccuracies in where the nearest ink-free pixel is.
    contrast = np.abs(local.mean(axis=-1) - guide)
    agreement = np.clip(1 - contrast / 0.16, 0, 1)
    blend = np.clip((mass - 0.10) / 0.45, 0, 1) * agreement
    paper = sample + blend[..., None] * (local - sample)
    return paper, seeds


def render_signed_field(raw, support, log_gain):
    """Apply an RGB log field, allowing a channel to darken for white balance."""
    if raw.shape != log_gain.shape or raw.shape[:2] != support.shape:
        raise ValueError("Raw scan, gain and support must share one raster")

    if not np.isfinite(log_gain).all():
        raise ValueError("The gain field must be finite")

    bounded = np.clip(log_gain, -np.log(2), np.log(6))
    requested = np.where(support[..., None], bounded, 0).astype(np.float32)
    linear = srgb_to_linear(raw)
    gain = np.exp(requested)
    peak = (linear * gain).max(axis=-1)
    limit = float(srgb_to_linear(np.float32([[254.49 / 255]]))[0, 0])
    # Keep the chroma change when managing headroom: scale the entire output
    # pixel, with no per-channel clipping or inventing lost highlight detail.
    ceiling = np.maximum(limit, linear.max(axis=-1))
    gain *= (ceiling / np.maximum(ceiling, peak))[..., None]
    corrected = linear_to_srgb(np.clip(linear * gain, 0, 1))
    unchanged = np.all(gain == 1, axis=-1)
    corrected[unchanged] = raw[unchanged]
    return FieldResult(corrected, requested, gain)


def paper_color_arms(raw, support, priors):
    """Compare cast consistency, explicit white stock, and a bounded RGB fit."""
    evidence = normalize_illumination(raw, support)
    sample = paper_log_rgb(raw, support, evidence)
    if sample is None:
        confidence = np.zeros(support.shape, dtype=np.float32)
        chroma = np.zeros_like(raw)
        tone = np.zeros_like(confidence)
        global_color = np.zeros(3, dtype=np.float32)
    else:
        paper, seeds = sample
        confidence = evidence.confidence
        tone = paper.mean(axis=-1)
        chroma = paper - tone[..., None]
        global_color = np.median(chroma[seeds], axis=0)
        global_color -= global_color.mean()

    color_fields = {}
    for name, residual in (
        ("paper-consistent", global_color - chroma),
        ("paper-neutral", -chroma),
    ):
        delta = np.clip(residual, -0.42, 0.42)
        delta -= delta.mean(axis=-1, keepdims=True)
        color_fields[name] = delta * confidence[..., None]

    # The explicit white-stock arm chooses fixed luminance, unlike the
    # chroma-only corrections. It is a convention, not absolute reflectance.
    white = float(srgb_to_linear(np.float32([[0.97]]))[0, 0])
    delta_tone = np.clip(np.log(white) - tone, -0.18, np.log(4))
    white_gain = (delta_tone * confidence)[..., None] + color_fields["paper-neutral"]
    fields = {"paper-white-signed": white_gain}
    bounded = np.log(np.clip(evidence.gain, 1, 4))
    for name, prior in {"bounded-classical": bounded, **priors}.items():
        luma = prior.mean(axis=-1, keepdims=True)
        for color, field in color_fields.items():
            # Outside credible evidence fall back to the original prior, not
            # to a desaturated version of its field.
            remainder = (1 - confidence[..., None]) * (prior - luma)
            fields[f"{name}-{color}"] = luma + field + remainder

    return {
        name: render_signed_field(raw, support, field) for name, field in fields.items()
    }


def paper_color_scores(estimate, target, truth, reconstructed):
    """Separate bright neutral paper and colorful print using reference pixels."""
    paper = (target.mean(axis=-1) > 0.62) & (np.ptp(target, axis=-1) < 0.075)
    colored = (target.mean(axis=-1) > 0.08) & (np.ptp(target, axis=-1) > 0.14)
    true_log = np.log(np.maximum(truth, 0.008))
    estimated_log = np.log(np.maximum(reconstructed, 0.008))
    error = estimated_log - true_log
    chroma_error = np.abs(error - error.mean(axis=-1, keepdims=True)).mean(axis=-1)
    luma_error = np.abs(estimate.mean(axis=-1) - target.mean(axis=-1))
    return {
        "neutral_paper_chroma_mae": (
            float(chroma_error[paper].mean()) if paper.any() else None
        ),
        "neutral_paper_luma_mae": (
            float(luma_error[paper].mean()) if paper.any() else None
        ),
        "neutral_paper_luma_p90": (
            float(np.quantile(luma_error[paper], 0.90)) if paper.any() else None
        ),
        "colored_print_chroma_mae": (
            float(chroma_error[colored].mean()) if colored.any() else None
        ),
        "colored_print_rgb_mae": (
            float(np.abs(estimate[colored] - target[colored]).mean())
            if colored.any()
            else None
        ),
    }
