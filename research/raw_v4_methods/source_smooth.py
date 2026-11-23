"""Separate plane fits for slowly varying light on the page and its backdrop."""

from dataclasses import dataclass

import numpy as np

from oneshotscan.pipeline.raw_scan import sample_grid
from research.raw_v4_methods.inference import apply_log_gain
from research.raw_v4_methods.source_light import _analysis


@dataclass(frozen=True)
class SmoothLight:
    coefficients: tuple[float, float, float]
    bright_anchor: float
    paper_residual: float
    paper_tiles: int
    exterior_tiles: int


def _tiles(light, inside, outside):
    h, w = light.shape
    step = max(12, min(h, w) // 14)
    samples = ([], [])
    for y in range(0, h - step + 1, step):
        for x in range(0, w - step + 1, step):
            patch = np.s_[y : y + step, x : x + step]
            point = (2 * (x + step / 2) / w - 1, 2 * (y + step / 2) / h - 1)
            if inside[patch].mean() > 0.98:
                samples[0].append((*point, np.percentile(light[patch], 85)))
            elif outside[patch].mean() > 0.98:
                samples[1].append((*point, np.percentile(light[patch], 85)))

    return tuple(np.array(s, dtype=np.float64).reshape(-1, 3) for s in samples)


def _fit(samples, minimum):
    if len(samples) < minimum or np.any(np.ptp(samples[:, :2], axis=0) < 0.30):
        return None

    design = np.column_stack((np.ones(len(samples)), samples[:, :2]))
    values = samples[:, -1]
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    for _ in range(8):
        error = np.abs(design @ coefficients - values)
        weight = np.sqrt(np.minimum(1, 0.075 / np.maximum(error, 1e-6)))
        coefficients = np.linalg.lstsq(
            design * weight[:, None], values * weight, rcond=None
        )[0]

    predicted = design @ coefficients
    residual = float(np.percentile(np.abs(predicted - values), 80))
    return coefficients, predicted, residual


def fit_smooth_light(photo, paper):
    """Backdrop affects only confirmation; allow separate unknown surface tones."""
    return fit_smooth_analysis(*_analysis(photo, paper))


def fit_smooth_analysis(light, inside, outside):
    page_tiles, outside_tiles = _tiles(light, inside, outside)
    page = _fit(page_tiles, 18)
    if page is None:
        return None, False

    coefficients, predicted, residual = page
    p10, p90 = np.percentile(predicted, (10, 90))
    if p90 - p10 < 0.22 or residual > 0.16:
        return None, False

    field = SmoothLight(
        tuple(map(float, coefficients)),
        float(p90),
        residual,
        len(page_tiles),
        len(outside_tiles),
    )
    environment = _fit(outside_tiles, 18)
    if environment is None:
        return field, False

    backdrop, _, backdrop_residual = environment
    # Compare differences over the paper coordinates, not the colors or
    # intercepts. A similar trend over different surfaces is corroboration.
    slopes = coefficients[1:]
    other = backdrop[1:]
    error = page_tiles[:, :2] @ (slopes - other)
    spread = np.percentile(error, 90) - np.percentile(error, 10)
    confirmed = (
        slopes @ other > 0
        and spread <= 0.10 + 0.26 * (p90 - p10)
        and backdrop_residual <= 0.21
    )
    return field, bool(confirmed)


def apply_smooth_light(raw, support, xy, source_hw, field):
    if field is None:
        return raw.copy()

    h, w = support.shape
    scale = np.asarray(source_hw[::-1])
    intercept, cx, cy = field.coefficients
    gain = np.empty((h, w), dtype=np.float32)
    u = np.linspace(0, 1, w)
    for start in range(0, h, 128):
        stop = min(start + 128, h)
        v = np.arange(start, stop) / (h - 1)
        coordinates = (
            2 * (sample_grid(xy, np.stack(np.meshgrid(u, v), -1)) + 0.5) / scale - 1
        )
        proposed = field.bright_anchor - intercept - coordinates @ np.array([cx, cy])
        gain[start:stop] = np.clip(proposed, 0, np.log(4))

    return apply_log_gain(raw, support, gain[..., None])
