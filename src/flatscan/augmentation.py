"""Train-only geometric and photometric perturbations with explicit visibility."""

import cv2
import numpy as np


def augment_capture(
    image: np.ndarray,
    xy: np.ndarray,
    visible: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    center = ((width - 1) / 2, (height - 1) / 2)
    transform = cv2.getRotationMatrix2D(
        center,
        angle=rng.uniform(-20, 20),
        scale=rng.uniform(0.8, 1.15),
    )
    transform[:, 2] += rng.uniform(-0.08, 0.08, size=2) * [width, height]
    result = cv2.warpAffine(
        image,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(float(value) for value in rng.uniform(0.0, 0.3, size=3)),
    )
    coordinates = np.asarray(xy) @ transform[:, :2].T + transform[:, 2]
    visibility = np.asarray(visible, dtype=bool).copy()
    visibility &= (
        np.isfinite(coordinates).all(axis=-1)
        & (coordinates[:, 0] >= 0)
        & (coordinates[:, 0] <= width - 1)
        & (coordinates[:, 1] >= 0)
        & (coordinates[:, 1] <= height - 1)
    )
    gain = rng.uniform(0.65, 1.35)
    channel_gain = rng.uniform(0.85, 1.15, size=(1, 1, 3))
    result = np.clip(result * gain * channel_gain + rng.uniform(-0.08, 0.08), 0, 1)
    result = np.power(result, rng.uniform(0.7, 1.4)).astype(np.float32)

    if rng.random() < 0.3:
        minimum = rng.uniform(0.15, 0.7, size=2) * [width, height]
        extent = rng.uniform(0.06, 0.2, size=2) * [width, height]
        x0, y0 = minimum.astype(int)
        x1, y1 = np.minimum(minimum + extent, [width, height]).astype(int)
        result[y0:y1, x0:x1] = rng.uniform(0, 1, size=3)
        covered = (
            (coordinates[:, 0] >= x0)
            & (coordinates[:, 0] < x1)
            & (coordinates[:, 1] >= y0)
            & (coordinates[:, 1] < y1)
        )
        visibility &= ~covered

    if rng.random() < 0.5:
        result = cv2.GaussianBlur(result, (0, 0), sigmaX=rng.uniform(0.3, 1.1))

    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(0.002, 0.02), size=result.shape)
        result = result + noise.astype(np.float32)

    return np.clip(result, 0, 1).astype(np.float32), coordinates, visibility


def _blur_scales(spatial_scale_xy: tuple[float, float]) -> np.ndarray:
    scale = np.asarray(spatial_scale_xy, dtype=float)

    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Blur scales must be finite positive xy factors")

    return scale


def augment_photometry(
    image: np.ndarray,
    rng: np.random.Generator,
    *,
    spatial_scale_xy: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Vary exposure and reference-frame blur without moving material nodes."""
    scale = _blur_scales(spatial_scale_xy)
    result = np.asarray(image, dtype=np.float32).copy()

    if rng.random() < 0.15:
        return result

    if rng.random() < 0.6:
        sigma = rng.uniform(0.15, 0.6) * scale
        result = cv2.GaussianBlur(result, (0, 0), sigmaX=sigma[0], sigmaY=sigma[1])

    gain = rng.uniform(0.65, 1.2)
    offset = rng.uniform(-0.03, 0.05)
    result = np.clip(result * gain + offset, 0, 1)
    result = np.power(result, rng.uniform(0.85, 1.15)).astype(np.float32)

    if rng.random() < 0.3:
        noise = rng.normal(0, rng.uniform(0.001, 0.006), result.shape)
        result += noise.astype(np.float32)

    return np.clip(result, 0, 1).astype(np.float32)


def fixed_validation_exposure(
    image: np.ndarray,
    *,
    spatial_scale_xy: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Apply the same deterministic exposure and blur in a declared pixel frame."""
    sigma = 0.35 * _blur_scales(spatial_scale_xy)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma[0], sigmaY=sigma[1])
    return np.clip(blurred * 0.75 + 0.03, 0, 1).astype(np.float32)
