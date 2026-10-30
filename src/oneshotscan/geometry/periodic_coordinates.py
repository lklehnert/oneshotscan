"""Redundant periodic material coordinates and numerical phase-order decoding."""

from dataclasses import dataclass

import numpy as np


FREQUENCIES = (0.5, 2.0, 8.0, 32.0)


def checked_frequencies(frequencies):
    values = np.asarray(frequencies, dtype=float)

    if (
        values.ndim != 1
        or not 2 <= len(values) <= 8
        or not np.isfinite(values).all()
        or values[0] != 0.5
        or (np.diff(values) <= 0).any()
        or values[-1] > 128
        or not np.allclose(values[1:] / values[:-1], np.rint(values[1:] / values[:-1]))
    ):
        raise ValueError("Increasing harmonic frequencies must start at one half")

    return values


def encode_periodic(material_uv, frequencies=FREQUENCIES):
    material_uv = np.asarray(material_uv, dtype=float)
    frequencies = checked_frequencies(frequencies)

    if (
        material_uv.ndim < 1
        or material_uv.shape[-1] != 2
        or not np.isfinite(material_uv).all()
        or (material_uv < 0).any()
        or (material_uv > 1).any()
    ):
        raise ValueError("Periodic targets require finite unit-square material points")

    angles = 2 * np.pi * material_uv[..., None] * frequencies
    return np.stack((np.cos(angles), np.sin(angles)), axis=-1)


@dataclass(frozen=True)
class DecodedPeriodic:
    material_uv: np.ndarray
    valid: np.ndarray
    circular_residual: np.ndarray
    minimum_modulation: np.ndarray
    domain_projection: np.ndarray


def decode_periodic(
    codes,
    frequencies=FREQUENCIES,
    *,
    maximum_residual=0.2,
    minimum_modulation=0.05,
):
    frequencies = checked_frequencies(frequencies)
    codes = np.asarray(codes, dtype=float)

    if (
        codes.ndim < 3
        or codes.shape[-3:] != (2, len(frequencies), 2)
        or not np.isfinite(codes).all()
        or not np.isfinite(maximum_residual)
        or not 0 < maximum_residual <= 4
        or not np.isfinite(minimum_modulation)
        or minimum_modulation <= 0
    ):
        raise ValueError("Phase decoding requires finite two-axis harmonic codes")

    modulation = np.linalg.norm(codes, axis=-1)
    unit = codes / np.maximum(modulation[..., None], 1e-12)
    angles = np.arctan2(unit[..., 1], unit[..., 0])
    coarse_angle = angles[..., 0]
    lower_half = unit[..., 0, 1] < 0
    nearest_endpoint = (unit[..., 0, 0] < 0).astype(float)
    estimate = np.where(lower_half, nearest_endpoint, coarse_angle / np.pi)

    for index, frequency in enumerate(frequencies[1:], start=1):
        wrapped = angles[..., index] / (2 * np.pi)
        order = np.rint(frequency * estimate - wrapped)
        estimate = (wrapped + order) / frequency

    initial = estimate.copy()
    radius = 0.49 / frequencies[-1]
    lower = initial - radius
    upper = initial + radius
    curvature = np.sum((2 * np.pi * frequencies) ** 2)

    for _ in range(8):
        residual_angle = 2 * np.pi * estimate[..., None] * frequencies - angles
        gradient = np.sum(np.sin(residual_angle) * (2 * np.pi * frequencies), axis=-1)
        step = np.clip(gradient / curvature, -radius / 2, radius / 2)
        estimate = np.clip(estimate - step, lower, upper)

    in_domain = (estimate >= -0.003) & (estimate <= 1.003)
    projected = (estimate < 0) | (estimate > 1)
    estimate = np.clip(estimate, 0, 1)
    reconstructed = encode_periodic(estimate, frequencies)
    residual = np.mean(np.sum((reconstructed - unit) ** 2, axis=-1), axis=-1)
    minimum = modulation.min(axis=(-1, -2))
    valid = (
        in_domain.all(axis=-1)
        & (residual.max(axis=-1) <= maximum_residual)
        & (minimum >= minimum_modulation)
    )
    return DecodedPeriodic(estimate, valid, residual, minimum, projected)
