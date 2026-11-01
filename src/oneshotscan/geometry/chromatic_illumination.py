"""RGB-only selection and color-rank measurements on candidate paper patches."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from oneshotscan.geometry.contrast_outline import detect_contrast_outline
from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class ChromaticCueSettings:
    patch_radius: int = 4
    spacing: int = 20
    maximum_patches: int = 4096
    maximum_relative_texture: float = 0.035
    border_fraction: float = 0.01

    def validate(self):
        if self.patch_radius < 1 or self.spacing <= 2 * self.patch_radius:
            raise ValueError("Patch spacing must exceed the patch diameter")

        if self.maximum_patches < 8:
            raise ValueError("At least eight patches must be permitted")

        if not 0 < self.maximum_relative_texture < 1:
            raise ValueError("The texture threshold must lie between zero and one")

        if not 0 <= self.border_fraction < 0.1:
            raise ValueError("The border fraction must lie in [0, 0.1)")


def srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)

    if not np.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
        raise ValueError("RGB samples must be finite and lie in [0, 1]")

    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )


def color_rank(samples):
    """Measure affine color variation, without interpreting it as calibrated light."""
    samples = np.asarray(samples, dtype=np.float64)

    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("Color samples must have shape (N, 3)")

    if len(samples) < 8 or not np.isfinite(samples).all():
        raise ValueError("At least eight finite color samples are required")

    centered = samples - samples.mean(axis=0)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    singular_rms = singular_values / np.sqrt(len(samples))
    residual = np.sqrt(np.sum(singular_rms[1:] ** 2) / 3)
    relative = singular_rms / max(float(singular_rms[0]), 1e-12)

    return {
        "patches": len(samples),
        "centered_singular_rms": singular_rms.tolist(),
        "relative_singular_values": relative.tolist(),
        "best_affine_rank_one_residual_rms_per_channel": float(residual),
        "interpretation": "observed color rank; neither light rank nor shape accuracy",
    }


def _patch_observations(image, x, y, radius):
    patch = image[y - radius : y + radius + 1, x - radius : x + radius + 1]
    flattened = patch.reshape(-1, 3).astype(np.float64)
    median = np.median(flattened, axis=0)
    lower, upper = np.quantile(flattened, [0.1, 0.9], axis=0)
    relative_texture = float(np.max(upper - lower) / max(median.mean(), 0.05))
    noise = np.median(np.abs(flattened - median), axis=0) * 1.4826

    return median, relative_texture, noise


def select_paper_colors(photo, settings=ChromaticCueSettings()):
    """Select smooth bright patches using only the supplied RGB photograph."""
    settings.validate()
    image = as_float_image(photo, copy=False)
    outline = detect_contrast_outline(image)
    height, width = image.shape[:2]
    radius = settings.patch_radius
    inset = max(radius + 1, int(min(height, width) * settings.border_fraction))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1,) * 2)
    interior = cv2.erode(outline.mask.astype(np.uint8), kernel).astype(bool)
    luminance = image.mean(axis=-1)

    if not interior.any():
        raise ValueError("The detected page has no supported interior")

    brightness_floor = max(0.05, float(np.quantile(luminance[interior], 0.15)))
    candidates = []
    rejections = {"dark": 0, "clipped": 0, "texture": 0}

    for y in range(inset, height - inset, settings.spacing):
        for x in range(inset, width - inset, settings.spacing):
            if not interior[y, x]:
                continue

            median, texture, noise = _patch_observations(image, x, y, radius)

            # The threshold uses float32 RGB; the patch median is float64.
            if median.mean() + 1e-7 < brightness_floor:
                rejections["dark"] += 1
                continue

            if median.max() >= 0.995 or median.min() <= 0.005:
                rejections["clipped"] += 1
                continue

            if texture > settings.maximum_relative_texture:
                rejections["texture"] += 1
                continue

            candidates.append((x, y, median, texture, noise))

    if len(candidates) > settings.maximum_patches:
        indices = np.linspace(
            0, len(candidates) - 1, settings.maximum_patches, dtype=int
        )
        candidates = [candidates[index] for index in indices]

    locations = np.array([[item[0], item[1]] for item in candidates], dtype=float)
    colors = np.array([item[2] for item in candidates], dtype=float)
    noises = np.array([item[4] for item in candidates], dtype=float)
    diagnostics = {
        "settings": asdict(settings),
        "selection_input": "ordinary RGB only",
        "learned_weights": False,
        "candidate_patches": len(candidates),
        "rejected_patches": rejections,
        "detected_interior_pixels": int(interior.sum()),
        "brightness_floor_encoded_rgb": brightness_floor,
        "median_within_patch_mad_scaled": (
            np.median(noises, axis=0).tolist() if len(noises) else None
        ),
        "within_patch_variation_is_not_a_sensor_noise_calibration": True,
    }

    return locations.reshape(-1, 2), colors.reshape(-1, 3), diagnostics


def measure_chromatic_cue(photo, settings=ChromaticCueSettings()):
    locations, colors, diagnostics = select_paper_colors(photo, settings)
    report = {
        "qualifies_scanner_accuracy": False,
        "scope": "RGB-selected candidate paper-color variation",
        "selection": diagnostics,
        "source_xy": locations.tolist(),
        "encoded_rgb": colors.tolist(),
    }

    if len(colors) < 8:
        report.update(
            status="insufficient_patches", encoded_rank=None, linear_rank=None
        )
        return report

    report.update(
        status="measured",
        encoded_rank=color_rank(colors),
        linear_rank=color_rank(srgb_to_linear(colors)),
        radiometric_assumption="standard sRGB inverse transfer; camera response unknown",
    )
    return report
