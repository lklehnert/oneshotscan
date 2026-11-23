"""Compare source-only regional success criteria using fixed v4 gain fields."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_followup.light import lighting_variants
from research.raw_v4_methods.chroma import chroma_fields
from research.raw_v4_methods.inference import apply_log_gain

REGIONAL_ARMS = ("regional-tone", "regional-support")
COMPARISON_ARMS = (
    "raw",
    "classical",
    "chroma-global",
    "bounded-classical",
    "fixed-half",
    *REGIONAL_ARMS,
)


def paper_weights(image, classical_gain, seeds, support):
    """Use plausible reflectance rather than observed brightness under shadow."""
    estimated = srgb_to_linear(image) * classical_gain
    tone = np.clip((estimated.min(axis=-1) - 0.50) / 0.38, 0, 1)
    tone = tone**2 * (3 - 2 * tone) * support

    sigma = max(1, 0.008 * min(tone.shape))
    density = cv2.GaussianBlur(
        np.float32(seeds), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
    )
    confidence = np.clip(density / 0.30, 0, 1)
    return tone, tone * confidence


def regional_variants(image, valid, paper=None):
    """Return all arms and their source-only selector maps for inspection."""
    valid = np.asarray(valid, dtype=bool)
    support = valid if paper is None else valid & np.asarray(paper, dtype=bool)
    original = lighting_variants(image, valid, paper)
    classical = original["classical"]
    neutral = original["neutral-smoothed"]
    chroma = chroma_fields(image, neutral.gain, neutral.paper_seed)["chroma-global"]
    bounded = np.log(np.clip(classical.gain, 1, 4))
    tone, seeded = paper_weights(image, classical.gain, classical.paper_seed, support)

    fields = {
        "chroma-global": chroma,
        "bounded-classical": bounded,
        "fixed-half": (chroma + bounded) * 0.5,
        "regional-tone": chroma + tone[..., None] * (bounded - chroma),
        "regional-support": chroma + seeded[..., None] * (bounded - chroma),
    }
    result = {"raw": original["raw"].image, "classical": classical.image}
    for name, field in fields.items():
        result[name] = apply_log_gain(image, support, field)

    return result, {"regional-tone": tone, "regional-support": seeded}
