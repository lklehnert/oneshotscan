"""Limited global and local chromatic gains from observed paper seeds."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear

CHROMA_ARMS = ("chroma-global", "chroma-local")


def chroma_fields(image, neutral_gain, seeds):
    neutral = np.log(neutral_gain)[..., None]
    if not seeds.any():
        return {name: np.zeros_like(image, dtype=np.float32) for name in CHROMA_ARMS}

    log_rgb = np.log(np.maximum(srgb_to_linear(image), 0.003))
    log_rgb -= log_rgb.mean(axis=-1, keepdims=True)
    global_color = np.median(log_rgb[seeds], axis=0)
    global_color -= global_color.mean()

    weight = seeds.astype(np.float32)
    sigma = max(1.0, 0.055 * min(seeds.shape))
    mass = cv2.GaussianBlur(weight, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    numerator = cv2.GaussianBlur(
        log_rgb * weight[..., None], (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
    )
    local_color = numerator / np.maximum(0.05, mass[..., None])
    confidence = np.clip((mass - 0.05) / 0.25, 0, 1)
    local_color = global_color + confidence[..., None] * (local_color - global_color)

    result = {}
    for name, color in zip(CHROMA_ARMS, (global_color, local_color), strict=True):
        chroma = np.clip(-0.65 * color, -0.14, 0.14)
        result[name] = np.where(neutral > 0, np.maximum(neutral + chroma, 0), 0)

    return result
