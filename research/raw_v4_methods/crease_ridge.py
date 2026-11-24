"""Test for the narrow dark/bright pair expected beside a raised crease."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear


def _line_kernel(dx, dy, radius):
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    x, y = round(radius * dx), round(radius * dy)
    cv2.line(kernel, (radius - x, radius - y), (radius + x, radius + y), 1)
    return kernel / kernel.sum()


def _shift(image, dx, dy):
    h, w = image.shape[:2]
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def _ramp(values, low, high):
    x = np.clip((values - low) / (high - low), 0, 1)
    return x * x * (3 - 2 * x)


def ridge_residual(corrected, support):
    """Estimate additional attenuation only along an observed dark/bright pair.

    Straight dark bands with no brighter shoulder are intentionally rejected.
    This is corroborating evidence only: paired dark/light printing can still
    look like a crease, and a cast shadow need not have a highlight at all.
    """
    short = min(support.shape)
    result = np.zeros(support.shape, dtype=np.float32)
    if short < 48 or not support.any():
        return result

    rgb = srgb_to_linear(corrected)
    log_rgb = np.log(np.maximum(rgb, 0.009))
    gray = log_rgb.mean(axis=-1)
    chroma = np.max(np.abs(log_rgb - gray[..., None]), axis=-1)
    brightness = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    support = cv2.erode(
        np.float32(support),
        np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    radius = max(4, round(0.038 * short))

    for angle in np.arange(8) * (np.pi / 8):
        dx, dy = np.cos(angle), np.sin(angle)
        kernel = _line_kernel(dx, dy, radius)
        mass = cv2.filter2D(support, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        strip = cv2.filter2D(
            brightness * support, -1, kernel, borderType=cv2.BORDER_CONSTANT
        )
        strip /= np.maximum(mass, 0.05)
        for width in (0.009 * short, 0.018 * short):
            width = max(2.0, width)

            def across(distance, image=strip):
                return _shift(image, -distance * width * dy, distance * width * dx)

            left, right = across(-3), across(3)
            baseline = 0.5 * (left + right)
            deficit = baseline - strip
            near_left, near_right = across(-1.4), across(1.4)
            expected_offset = 1.4 * (right - left) / 6
            shoulder = np.maximum(
                near_left + expected_offset, near_right - expected_offset
            )
            shoulder -= baseline

            confidence = _ramp(deficit, 0.09, 0.19) * _ramp(shoulder, 0.06, 0.16)
            confidence *= 1 - _ramp(np.abs(left - right), 0.16, 0.32)
            confidence *= mass > 0.94
            confidence *= np.minimum(across(-3, mass), across(3, mass)) > 0.94
            confidence *= chroma < 0.35
            update = confidence * np.clip(deficit, 0, 0.48)
            np.maximum(result, update, out=result)

    return cv2.GaussianBlur(result, (3, 3), 0.65) * support
