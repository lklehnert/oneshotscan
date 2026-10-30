"""A training-free local-frequency hypothesis for the paper's source-plane metric.

Local second spectral moments are estimated through image derivatives. Treating
these as a material metric assumes homogeneous, approximately isotropic printed
texture. Ordinary typography can violate that assumption. The confidence field
measures image variation only; it is not a calibrated geometry probability.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.geometry.metric_rectangle import log_metric_from_tensor
from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class SpectralMetric:
    log_metric: np.ndarray
    confidence: np.ndarray
    diagnostics: dict


def _blur(values, sigma):
    return cv2.GaussianBlur(
        values, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )


def estimate_spectral_metric(photo, *, patch_sigma=9.0, shading_sigma=4.0):
    """Estimate a determinant-one metric from local normalized gradient moments."""
    image = as_float_image(photo, copy=False)

    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 16:
        raise ValueError(
            "Spectral measurements require an RGB image of at least 16 pixels"
        )

    if (
        not np.isfinite((patch_sigma, shading_sigma)).all()
        or not 2 <= patch_sigma <= 64
        or not 0.5 <= shading_sigma <= 32
    ):
        raise ValueError(
            "Spectral patch and shading scales are outside supported bounds"
        )

    luminance = image @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    slow = _blur(luminance, shading_sigma)
    contrast = (luminance - slow) / np.maximum(slow, 0.05)
    gradient_x = cv2.Sobel(contrast, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gradient_y = cv2.Sobel(contrast, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    mean = _blur(contrast, patch_sigma)
    variance = np.maximum(_blur(contrast * contrast, patch_sigma) - mean * mean, 0)
    xx = _blur(gradient_x * gradient_x, patch_sigma)
    xy = _blur(gradient_x * gradient_y, patch_sigma)
    yy = _blur(gradient_y * gradient_y, patch_sigma)
    energy = xx + yy
    regularizer = np.maximum(0.03 * energy, 1e-8)
    tensor = np.empty((*luminance.shape, 2, 2), dtype=np.float64)
    denominator = np.maximum(variance, 1e-8)
    tensor[..., 0, 0] = (xx + regularizer) / denominator
    tensor[..., 0, 1] = tensor[..., 1, 0] = xy / denominator
    tensor[..., 1, 1] = (yy + regularizer) / denominator
    coefficients = log_metric_from_tensor(tensor)
    confidence = np.clip(variance / 0.012, 0, 1) * np.clip(energy / 0.002, 0, 1)

    # Empty paper offers no metric measurement. Decay to the declared isotropic
    # prior instead of making an unsupported anisotropy look like a detection.
    coefficients *= confidence[..., None]
    coefficients = coefficients.astype(np.float32)
    diagnostics = {
        "method": "normalized local second gradient moments",
        "patch_sigma_source_px": float(patch_sigma),
        "shading_sigma_source_px": float(shading_sigma),
        "material_texture_assumption": "locally homogeneous and approximately isotropic",
        "tensor_ridge_fraction": 0.03,
        "confidence_mean": float(confidence.mean()),
        "confidence_above_half_fraction": float((confidence >= 0.5).mean()),
        "log_anisotropy_p95": float(
            np.quantile(np.linalg.norm(coefficients, axis=-1), 0.95)
        ),
        "learned_parameters": 0,
        "blank_region_prior": "isotropic source-plane metric",
    }
    return SpectralMetric(coefficients, confidence.astype(np.float32), diagnostics)
