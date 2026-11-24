"""Fit a bounded, separate exposure convention for an already estimated field."""

from dataclasses import dataclass

import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear


MAX_SHIFT = 0.9


def descriptor(image, corrected, requested_gain, support):
    """Use source and restored tones, without any document reference at inference."""
    if not support.any():
        return np.zeros(10), 0.0

    observed = image[support]
    restored = corrected[support]
    source_tone = np.log(np.maximum(srgb_to_linear(observed).mean(axis=-1), 0.015))
    restored_tone = np.log(np.maximum(srgb_to_linear(restored).mean(axis=-1), 0.015))
    field = requested_gain[support].mean(axis=-1)
    gain_q50, gain_q92 = np.quantile(field, (0.50, 0.92))

    # Flat/clean fields have no evidence for changing the page's exposure.
    confidence = np.clip((gain_q92 - 0.065) / 0.24, 0, 1)
    gate = confidence**2 * (3 - 2 * confidence)
    features = np.concatenate(
        (
            np.quantile(source_tone, (0.20, 0.50, 0.80, 0.96)),
            np.quantile(restored_tone, (0.50, 0.84, 0.96)),
            [np.median(np.ptp(restored, axis=-1)), gain_q50, gain_q92],
        )
    )
    return features, float(gate)


def shift_exposure(corrected, support, log_shift):
    """Apply a scalar signed shift without changing unsupported pixels or clipping."""
    if not np.isfinite(log_shift):
        raise ValueError("The exposure shift must be finite")

    log_shift = float(np.clip(log_shift, -MAX_SHIFT, MAX_SHIFT))
    if log_shift == 0 or not support.any():
        return corrected

    image = corrected[support]
    linear = srgb_to_linear(image)
    gain = np.full(len(linear), np.exp(log_shift), dtype=np.float32)
    if log_shift > 0:
        limit = float(srgb_to_linear(np.float32([[254.49 / 255]]))[0, 0])
        maximum = np.maximum(linear.max(axis=-1), 1e-8)
        gain = np.minimum(gain, np.maximum(1, limit / maximum))

    result = corrected.copy()
    changed = gain != 1
    image[changed] = linear_to_srgb(linear[changed] * gain[changed, None])
    result[support] = image
    return result


@dataclass(frozen=True)
class Gauge:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, features, gate):
        normalized = np.clip((features - self.center) / self.scale, -3, 3)
        estimate = self.coefficients[0] + normalized @ self.coefficients[1:]
        return np.asarray(gate) * np.clip(estimate, -MAX_SHIFT, MAX_SHIFT)


def fit_gauge(features, gate, target, weights, *, ridge):
    """Fit weighted ridge in log-exposure units on shadowed and clean replays."""
    weight = weights / weights.sum()
    center = np.average(features, axis=0, weights=weight)
    variance = np.average((features - center) ** 2, axis=0, weights=weight)
    scale = np.maximum(np.sqrt(variance), 0.045)
    normalized = np.clip((features - center) / scale, -3, 3)
    design = gate[:, None] * np.column_stack((np.ones(len(features)), normalized))
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] *= 0.15

    transpose = design.T * weight
    coefficients = np.linalg.solve(transpose @ design + penalty, transpose @ target)
    return Gauge(center, scale, coefficients)
