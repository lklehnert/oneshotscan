"""Training-only importance proxies derived from visible material coordinates."""

import cv2
import numpy as np
import torch


def importance_target(material_uv, label_support, foreground_mask):
    """Score curvature and compression without introducing silhouette gradients.

    This geometric proxy is supervision, not a definition of human interest.
    Unknown annotation pixels contribute neither derivatives nor training loss.
    """
    uv = np.asarray(material_uv, dtype=np.float32)
    support = np.asarray(label_support, dtype=bool)
    mask = np.asarray(foreground_mask, dtype=bool)

    if (
        uv.ndim != 3
        or uv.shape[-1] != 2
        or support.shape != uv.shape[:2]
        or mask.shape != support.shape
        or not np.isfinite(uv[support]).all()
        or min(support.shape) < 8
    ):
        raise ValueError(
            "Importance labels need finite HWC material UV and support masks"
        )

    valid = cv2.erode(
        (support & mask).astype(np.uint8),
        np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)

    if valid.sum() < 16:
        raise ValueError("Too little fully observed area for importance supervision")

    height, width = support.shape
    dy, dx = np.gradient(uv, axis=(0, 1))
    dyy = np.gradient(dy, axis=0) * (height - 1) ** 2
    dxx = np.gradient(dx, axis=1) * (width - 1) ** 2
    curvature = np.linalg.norm(dxx, axis=-1) + np.linalg.norm(dyy, axis=-1)
    stretch = np.sqrt(
        np.square(dx * (width - 1)).sum(-1) + np.square(dy * (height - 1)).sum(-1)
    )

    def robust_score(values):
        low = float(np.quantile(values[valid], 0.2))
        high = float(np.quantile(values[valid], 0.95))
        return np.clip((values - low) / max(high - low, 0.05), 0, 1)

    scores = 0.05 + 0.6 * robust_score(curvature) + 0.35 * robust_score(stretch)
    numerator = cv2.GaussianBlur(scores * valid, (9, 9), 1.5)
    denominator = cv2.GaussianBlur(valid.astype(np.float32), (9, 9), 1.5)
    target = np.full(support.shape, 0.05, dtype=np.float32)
    target[valid] = numerator[valid] / np.maximum(denominator[valid], 1e-6)
    target[~mask] = 0
    return target, valid


def roi_loss(prediction, target, valid):
    """Calibrate importance values and their normalized sampling distribution."""
    valid = valid.to(prediction.dtype)
    count = valid.flatten(1).sum(1)

    if (count == 0).any():
        raise ValueError("ROI loss needs supervised pixels in every capture")

    mse = ((prediction - target).square() * valid).flatten(1).sum(1) / count
    predicted_mass = (prediction * valid).flatten(1).clamp_min(1e-9)
    expected_mass = (target * valid).flatten(1).clamp_min(1e-9)
    predicted_mass = predicted_mass / predicted_mass.sum(1, keepdim=True)
    expected_mass = expected_mass / expected_mass.sum(1, keepdim=True)
    kl = (expected_mass * (expected_mass.log() - predicted_mass.log())).sum(1)
    return (mse + 0.1 * kl).mean(), {"mse": mse, "kl": kl}
