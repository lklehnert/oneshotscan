"""Untrained spectral edge-spread measurements from one ordinary RGB photo.

The measured channel variances have native source-pixel-squared units. They
are optical-cue candidates; the extractor does not infer depth, camera
parameters, material coordinates or a rectification map.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.special import erf

from oneshotscan.geometry.contrast_outline import detect_contrast_outline
from oneshotscan.geometry.resample import as_float_image, bilinear_samples


@dataclass(frozen=True)
class EdgeBlurConfig:
    maximum_candidates: int = 4096
    profile_radius: float = 4.0
    profile_samples: int = 33
    minimum_contrast: float = 0.08
    maximum_negative_mass: float = 0.08
    maximum_relative_fit_rms: float = 0.06
    selection_cell_edge: int = 24
    candidates_per_cell: int = 6

    def __post_init__(self):
        integers = (
            self.maximum_candidates,
            self.profile_samples,
            self.selection_cell_edge,
            self.candidates_per_cell,
        )

        if any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("Edge selection counts must be positive integers")

        if self.profile_samples < 9 or self.profile_samples % 2 != 1:
            raise ValueError("An odd profile sample count of at least nine is required")

        fractions = (
            self.minimum_contrast,
            self.maximum_negative_mass,
            self.maximum_relative_fit_rms,
        )

        if any(not np.isfinite(value) or not 0 < value < 1 for value in fractions):
            raise ValueError("Contrast and fit thresholds must lie strictly in (0, 1)")

        if not np.isfinite(self.profile_radius) or self.profile_radius < 1:
            raise ValueError(
                "A finite profile radius of at least one pixel is required"
            )


def edge_spread_moments(profiles, offsets, *, configuration=EdgeBlurConfig()):
    """Fit a blurred-step moment model separately to each spectral channel.

    Opposite edge polarities are normalized independently. Negative derivative
    mass rejects profiles with adjacent strokes or other nonmonotone structure.
    A Gaussian-step residual checks the moment interpretation. This rejects
    insufficient evidence instead of assigning a blur width to every location.
    """
    profiles = np.asarray(profiles, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)

    if (
        profiles.ndim != 3
        or profiles.shape[-1] != 3
        or offsets.shape != (profiles.shape[1],)
        or len(offsets) < 9
        or not np.isfinite(profiles).all()
        or not np.isfinite(offsets).all()
        or (profiles < 0).any()
        or (profiles > 1).any()
    ):
        raise ValueError(
            "Finite RGB profiles in [0, 1] and matching offsets are required"
        )

    steps = np.diff(offsets)

    if (steps <= 0).any() or not np.allclose(steps, steps[0]):
        raise ValueError("Profile offsets must be increasing and uniformly spaced")

    low = profiles[:, :3].mean(axis=1)
    high = profiles[:, -3:].mean(axis=1)
    signed_contrast = high - low
    polarity = np.where(signed_contrast >= 0, 1.0, -1.0)
    derivative = np.diff(profiles, axis=1) * polarity[:, None]
    positive = np.maximum(derivative, 0)
    negative = np.maximum(-derivative, 0).sum(axis=1)
    mass = positive.sum(axis=1)
    denominator = np.maximum(mass, 1e-12)
    centers = (offsets[1:] + offsets[:-1]) / 2
    centroid = (positive * centers[None, :, None]).sum(axis=1) / denominator
    centered = centers[None, :, None] - centroid[:, None]
    variance = (positive * centered**2).sum(axis=1) / denominator

    # The finite-difference derivative averages over a sampling interval.
    variance = np.maximum(variance - steps[0] ** 2 / 12, 0)
    sigma = np.sqrt(np.maximum(variance, 1e-8))
    step = 0.5 * (
        1
        + erf(
            (offsets[None, :, None] - centroid[:, None]) / (sigma[:, None] * np.sqrt(2))
        )
    )
    fitted = low[:, None] + signed_contrast[:, None] * step
    fit_rms = np.sqrt(np.mean((fitted - profiles) ** 2, axis=1))
    contrast = np.abs(signed_contrast)
    relative_fit_rms = fit_rms / np.maximum(contrast, 1e-12)
    negative_fraction = negative / denominator
    valid = (
        (contrast >= configuration.minimum_contrast)
        & (negative_fraction <= configuration.maximum_negative_mass)
        & (relative_fit_rms <= configuration.maximum_relative_fit_rms)
        & (np.abs(centroid) <= configuration.profile_radius / 2)
        & (sigma >= 0.15)
        & (sigma <= configuration.profile_radius / 2)
    )
    return {
        "variance_source_px_squared": variance,
        "centroid_source_px": centroid,
        "absolute_contrast": contrast,
        "negative_derivative_fraction": negative_fraction,
        "relative_fit_rms": relative_fit_rms,
        "channel_valid": valid,
    }


def _select_edges(image, mask, configuration):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.6)
    horizontal = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    vertical = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    magnitude = np.hypot(horizontal, vertical)
    maxima = magnitude >= cv2.dilate(magnitude, np.ones((3, 3), dtype=np.uint8))
    selected = maxima & (magnitude >= 0.025) & mask
    border = int(np.ceil(configuration.profile_radius)) + 2
    selected[:border] = False
    selected[-border:] = False
    selected[:, :border] = False
    selected[:, -border:] = False
    rows, columns = np.nonzero(selected)
    order = np.argsort(-magnitude[rows, columns], kind="stable")
    occupancy = {}
    kept = []

    for index in order:
        cell = (
            int(columns[index] // configuration.selection_cell_edge),
            int(rows[index] // configuration.selection_cell_edge),
        )
        count = occupancy.get(cell, 0)

        if count >= configuration.candidates_per_cell:
            continue

        occupancy[cell] = count + 1
        kept.append(index)

        if len(kept) >= configuration.maximum_candidates:
            break

    rows, columns = rows[kept], columns[kept]
    points = np.column_stack((columns, rows)).astype(np.float64)
    normals = np.column_stack((horizontal[rows, columns], vertical[rows, columns]))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return points, normals


def spectral_edge_blur(photo, *, configuration=EdgeBlurConfig()):
    """Select and measure edges using RGB alone, without calibration metadata."""
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("One ordinary RGB photograph is required")

    outline = detect_contrast_outline(image)
    points, normals = _select_edges(image, outline.mask, configuration)
    offsets = np.linspace(
        -configuration.profile_radius,
        configuration.profile_radius,
        configuration.profile_samples,
    )
    tangent = np.stack((-normals[:, 1], normals[:, 0]), axis=1)
    locations = (
        points[:, None, None]
        + normals[:, None, None] * offsets[None, :, None, None]
        + tangent[:, None, None] * np.array([-0.75, 0, 0.75])[None, None, :, None]
    )
    colors, supported = bilinear_samples(image, locations.reshape(-1, 2))
    profiles = colors.reshape(len(points), len(offsets), 3, 3).mean(axis=2)
    moments = edge_spread_moments(profiles, offsets, configuration=configuration)
    valid = moments.pop("channel_valid").all(axis=1)
    valid &= supported.reshape(len(points), len(offsets), 3).all(axis=(1, 2))
    variances = moments["variance_source_px_squared"][valid]
    differences = variances[:, [0, 2]] - variances[:, 1:2]
    return {
        "points_source_px": points[valid],
        "normal_source_axes": normals[valid],
        "profiles_rgb": profiles[valid],
        "profile_offsets_source_px": offsets,
        "spectral_variance_difference_source_px_squared": differences,
        **{name: value[valid] for name, value in moments.items()},
        "diagnostics": {
            "schema": "oneshotscan-spectral-edge-blur-v1",
            "uses_learned_weights": False,
            "input_contract": "ordinary RGB only; no camera metadata",
            "candidate_edges": len(points),
            "accepted_edges": int(valid.sum()),
            "configuration": asdict(configuration),
            "page_selection": outline.diagnostics,
            "depth_inferred": False,
        },
    }
