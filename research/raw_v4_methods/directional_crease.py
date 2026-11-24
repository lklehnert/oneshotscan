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
    return _estimate(corrected, support, verify_contrast=False)[0]


def compare_crease_detail(corrected, support):
    """Return the shape-only and contrast-verified estimates, with one search."""
    return _estimate(corrected, support, verify_contrast=True)


def _estimate(corrected, support, *, verify_contrast):
    short = min(support.shape)
    detail = np.zeros(support.shape, dtype=np.float32)
    if short < 48 or not support.any():
        return detail, detail if verify_contrast else None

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
    if verify_contrast:
        heading = np.zeros(support.shape, dtype=np.uint8)
        widths = np.zeros_like(detail)

    for index in range(8):
        angle = index * (np.pi / 8)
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
            if verify_contrast:
                stronger = candidate > detail
                heading[stronger] = index
                widths[stronger] = width

            np.maximum(detail, candidate, out=detail)

    def finish(field):
        return cv2.GaussianBlur(field, (3, 3), 0.55) * interior

    verified = None
    if verify_contrast:
        verified = finish(_contrast_detail(gray, interior, detail, heading, widths))
    return finish(detail), verified


def _strip_vote(left, center, right):
    """Distinguish multiplication of two tones from replacement of those tones.

    Each strip supplies a dark and a bright log-intensity statistic. Matching
    flank contrast makes them a usable reference. If there is no texture on
    either flank, the measurement deliberately supplies no vote.
    """
    bands = np.stack((left, center, right), axis=0)
    dark, bright = np.quantile(bands, (0.24, 0.82), axis=-1)
    contrast = bright - dark
    available = _ramp(np.minimum(contrast[0], contrast[2]), 0.28, 0.48)
    available *= 1 - _ramp(np.abs(contrast[0] - contrast[2]), 0.12, 0.32)

    dark_depth = 0.5 * (dark[0] + dark[2]) - dark[1]
    bright_depth = 0.5 * (bright[0] + bright[2]) - bright[1]
    depth = np.minimum(dark_depth, bright_depth)
    agreement = 1 - _ramp(np.abs(dark_depth - bright_depth), 0.11, 0.30)
    corroborate = available * agreement * _ramp(depth, 0.05, 0.20)
    reject = available * (1 - agreement)
    return depth, corroborate, reject


def _contrast_detail(gray, interior, detail, heading, widths):
    """Verify candidate valleys using three parallel strips on the scan."""
    updated = detail.copy()
    radius = max(8, round(0.053 * min(gray.shape)))
    tangent = np.linspace(-radius, radius, 31, dtype=np.float32)[None, :]

    for index in range(8):
        ys, xs = np.where((heading == index) & (detail >= 0.012))
        angle = index * (np.pi / 8)
        dx, dy = np.float32(np.cos(angle)), np.float32(np.sin(angle))

        for start in range(0, len(ys), 4096):
            selection = slice(start, start + 4096)
            y, x = ys[selection], xs[selection]
            radius_normal = 3 * widths[y, x][:, None]
            location_x = x.astype(np.float32)[:, None] + dx * tangent
            location_y = y.astype(np.float32)[:, None] + dy * tangent
            strips = []
            contained = np.ones(len(y), dtype=bool)

            for side in (-1, 0, 1):
                map_x = location_x - side * dy * radius_normal
                map_y = location_y + side * dx * radius_normal
                flags = cv2.remap(interior, map_x, map_y, cv2.INTER_LINEAR)
                contained &= np.min(flags, axis=-1) >= 0.999
                strips.append(cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR))

            depth, corroborate, reject = _strip_vote(*strips)
            prior = detail[y, x]
            update = prior * (1 - 0.90 * reject)
            update += (
                0.72 * corroborate * np.maximum(np.clip(depth, 0, 0.60) - prior, 0)
            )
            updated[y, x] = np.where(contained, update, prior)

    return updated
