"""Invert a backward map for post-inference diagnostics."""

import numpy as np

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.resample import bilinear_samples


def inverse_points(
    backward: BackwardMap, source_xy: np.ndarray, initial_xy: np.ndarray
):
    guess = initial_xy.copy()
    height, width = backward.valid.shape
    derivative_y, derivative_x = np.gradient(backward.xy, axis=(0, 1))

    for _ in range(12):
        projected, inside = bilinear_samples(backward.xy, guess)
        column_derivative, _ = bilinear_samples(derivative_x, guess)
        row_derivative, _ = bilinear_samples(derivative_y, guess)
        residual = projected - source_xy
        determinant = (
            column_derivative[:, 0] * row_derivative[:, 1]
            - column_derivative[:, 1] * row_derivative[:, 0]
        )
        safe = (
            inside & np.isfinite(residual).all(axis=-1) & (np.abs(determinant) > 1e-8)
        )
        step = np.zeros_like(guess)
        step[safe, 0] = (
            row_derivative[safe, 1] * residual[safe, 0]
            - row_derivative[safe, 0] * residual[safe, 1]
        ) / determinant[safe]
        step[safe, 1] = (
            -column_derivative[safe, 1] * residual[safe, 0]
            + column_derivative[safe, 0] * residual[safe, 1]
        ) / determinant[safe]
        guess -= np.clip(step, -16.0, 16.0)
        guess[:, 0] = np.clip(guess[:, 0], 0.0, width - 1)
        guess[:, 1] = np.clip(guess[:, 1], 0.0, height - 1)

    projected, inside = bilinear_samples(backward.xy, guess)
    mask_value, _ = bilinear_samples(backward.valid.astype(float), guess)
    converged = (
        inside
        & (mask_value > 0.99)
        & (np.linalg.norm(projected - source_xy, axis=-1) < 0.05)
    )
    return guess, converged
