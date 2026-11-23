"""Evaluate restrained white-paper gains separately from raw RGB rendering."""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_illumination,
    srgb_to_linear,
)
from oneshotscan.pipeline.raw_scan import sample_grid

NEW_ARMS = ("neutral", "neutral-smoothed")
GATED_ARM = "neutral-smoothed-gated"
ARMS = ("raw", "classical", *NEW_ARMS, GATED_ARM)


@dataclass(frozen=True)
class LightingVariant:
    image: np.ndarray
    gain: np.ndarray
    paper_seed: np.ndarray


def projected_paper(mask, grid, output_hw, *, tile_rows=128):
    """Project the frozen source prediction without treating it as validity."""
    source = np.asarray(mask, dtype=np.float32) / 255
    height, width = output_hw
    u, v = np.linspace(0, 1, width), np.arange(height) / (height - 1)
    projected = np.zeros(output_hw, dtype=bool)
    for start in range(0, height, tile_rows):
        stop = min(height, start + tile_rows)
        locations = sample_grid(grid, np.stack(np.meshgrid(u, v[start:stop]), -1))
        samples, supported = bilinear_samples(source, locations)
        projected[start:stop] = supported & (samples >= 0.95)
    return projected


def _normalized_blur(values, seeds, sigma, fallback):
    weight = seeds.astype(np.float32)
    mass = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    numerator = cv2.GaussianBlur(
        values * weight, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
    )
    estimate = np.divide(numerator, mass, out=fallback.copy(), where=mass >= 0.05)
    return estimate, mass


def clearly_dim_or_shaded(image, seeds):
    if not seeds.any():
        return False

    p10, p50, p90 = np.percentile(image[seeds].mean(axis=-1), (10, 50, 90))
    return bool(p50 <= 0.75 or (p10 <= 0.80 and p90 - p10 >= 0.10))


def lighting_variants(image, valid, paper=None):
    """All arms see the same analysis support. Raw and validity stay unchanged."""
    image = np.asarray(image, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != image.shape[:2] or (
        paper is not None and np.shape(paper) != valid.shape
    ):
        raise ValueError("Masks must match the scan shape")

    eligible = valid if paper is None else valid & np.asarray(paper, dtype=bool)
    legacy = normalize_illumination(image, eligible)
    no_gain = np.ones(valid.shape, dtype=np.float32)
    seeds = legacy.paper_support
    variants = {
        "raw": LightingVariant(image, no_gain, seeds),
        "classical": LightingVariant(legacy.image, legacy.gain, seeds),
    }
    if not seeds.any():
        for name in (*NEW_ARMS, GATED_ARM):
            variants[name] = LightingVariant(image.copy(), no_gain.copy(), seeds)
        return variants

    data = srgb_to_linear(image)
    log_rgb = np.log(np.maximum(data, 0.003)).mean(axis=-1)
    nearest = np.log(np.maximum(legacy.illumination, 0.003)).mean(axis=-1)
    short_side = min(valid.shape)
    coarse, _ = _normalized_blur(log_rgb, seeds, max(1, 0.0125 * short_side), nearest)
    fine, coverage = _normalized_blur(
        log_rgb, seeds, max(1, 0.0025 * short_side), coarse
    )
    weight = np.clip((coverage - 0.2) / 0.35, 0, 1)
    smoothed = coarse + weight * (fine - coarse)

    target = srgb_to_linear(np.float32([[0.97]]))[0, 0]
    # Cap the same gain for all channels before newly saturating an RGB value.
    ceiling = srgb_to_linear(np.float32([[254.49 / 255]]))[0, 0]
    peak = data.max(axis=-1)
    headroom = np.divide(ceiling, np.maximum(peak, 1e-6))
    may_brighten = eligible & (peak < ceiling)
    for name, estimate in zip(NEW_ARMS, (nearest, smoothed), strict=True):
        requested = np.clip(target / np.exp(estimate), 1, 3)
        bounded = 1 + legacy.confidence * (requested - 1)
        gain = np.where(may_brighten, np.clip(bounded, 1, headroom), 1)
        corrected = linear_to_srgb(data * gain[..., None])
        corrected[gain == 1] = image[gain == 1]
        variants[name] = LightingVariant(corrected, gain, seeds)

    variants[GATED_ARM] = (
        variants["neutral-smoothed"]
        if clearly_dim_or_shaded(image, seeds)
        else variants["raw"]
    )
    return variants
