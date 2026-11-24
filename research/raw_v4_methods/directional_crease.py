"""Tangential paper measurements for creases too narrow for disk closing."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.crease_ridge import _line_kernel, _ramp, _shift


def crease_detail(corrected, support):
    """Estimate missing achromatic gain from supported, tapered valleys.

    Close along the candidate crease rather than across it. The two flanks
    set a local linear reference, leaving an underlying gradient intact.
    A narrow painted stripe can still be indistinguishable from a crease.
    """
    short = min(support.shape)
    detail = np.zeros(support.shape, dtype=np.float32)
    if short < 48 or not support.any():
        return detail

    log_rgb = np.log(np.maximum(srgb_to_linear(corrected), 0.008))
    gray = log_rgb.mean(axis=-1)
    chroma = log_rgb - gray[..., None]
    interior = cv2.erode(
        support.astype(np.uint8),
        np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(np.float32)
    length = max(4, round(0.028 * short))
    closing = max(1, round(0.008 * short))

    for angle in np.arange(8) * (np.pi / 8):
        dx, dy = np.cos(angle), np.sin(angle)
        along = _line_kernel(dx, dy, length)
        kernel = np.uint8(_line_kernel(dx, dy, closing) > 0)
        envelope = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        mass = cv2.filter2D(interior, -1, along, borderType=cv2.BORDER_CONSTANT)
        band = cv2.filter2D(envelope * interior, -1, along) / np.maximum(mass, 0.05)

        for fraction in (0.004, 0.007, 0.012, 0.020):
            width = max(1.2, fraction * short)

            def sample(values, offset):
                return _shift(values, -offset * width * dy, offset * width * dx)

            left, right = sample(band, -3), sample(band, 3)
            center = 0.5 * (left + right)
            slope = (right - left) / 6
            depth = center - band
            scale = np.maximum(depth, 0.06)

            close_left = (center - slope - sample(band, -1)) / scale
            close_right = (center + slope - sample(band, 1)) / scale
            far_left = (center - 2 * slope - sample(band, -2)) / scale
            far_right = (center + 2 * slope - sample(band, 2)) / scale

            # Dark bands and sharp steps often fail the expected symmetric
            # decay, even when they show a large central deficit.
            near = np.maximum(close_left, close_right)
            far = np.maximum(far_left, far_right)
            shape = (1 - _ramp(near, 0.69, 0.90)) * (1 - _ramp(far, 0.21, 0.52))
            shape *= 1 - _ramp(abs(close_left - close_right), 0.26, 0.65)

            color_error = np.max(abs(sample(chroma, 3) - sample(chroma, -3)), axis=-1)
            flank_support = np.minimum(sample(mass, -3), sample(mass, 3))
            confidence = shape * _ramp(depth, 0.075, 0.25)
            confidence *= 1 - _ramp(abs(right - left), 0.14, 0.38)
            confidence *= 1 - _ramp(color_error, 0.08, 0.25)
            confidence *= (mass > 0.95) & (flank_support > 0.95)

            candidate = (0.35 + 0.45 * confidence) * confidence
            candidate *= np.clip(depth, 0, 0.60)
            np.maximum(detail, candidate, out=detail)

    return cv2.GaussianBlur(detail, (3, 3), 0.55) * interior
