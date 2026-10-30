"""Template-free patch statistics for screening a classical geometry objective."""

import cv2
import numpy as np


def _gray(image):
    image = np.asarray(image)

    if (
        image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 32
        or not np.issubdtype(image.dtype, np.floating)
        or not np.isfinite(image).all()
        or image.min() < 0
        or image.max() > 1
    ):
        raise ValueError("Texture statistics require finite float RGB in [0, 1]")

    return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)


def texture_regularity(image, *, patch_size=48, centers=None):
    """Measure normalized local rank without a learned model or flat template.

    Smaller nuclear/Frobenius ratios indicate lower-rank patches. This statistic
    does not establish geometric correctness. Blur and content changes can alter
    it; the screening experiment reports those controls explicitly. Fixed centers
    let an experiment compare candidates without choosing different content.
    """
    gray = _gray(image)

    if (
        type(patch_size) is not int
        or patch_size < 16
        or patch_size % 2
        or patch_size > min(gray.shape)
    ):
        raise ValueError("Patch size must be even and fit within the image")

    half = patch_size // 2

    if centers is None:
        xs = np.linspace(half, gray.shape[1] - half, 5)
        ys = np.linspace(half, gray.shape[0] - half, 7)
        x, y = np.meshgrid(xs, ys)
        centers = np.stack((x.ravel(), y.ravel()), axis=-1)

    centers = np.asarray(centers, dtype=np.float64)

    if (
        centers.ndim != 2
        or centers.shape[1] != 2
        or not len(centers)
        or not np.isfinite(centers).all()
        or (centers < half).any()
        or (centers[:, 0] > gray.shape[1] - half).any()
        or (centers[:, 1] > gray.shape[0] - half).any()
    ):
        raise ValueError("Patch centers must have complete image support")

    # Suppress slowly varying shading before measuring local texture rank.
    highpass = gray - cv2.GaussianBlur(gray, (0, 0), 4.0)
    ranks, contrasts, coherences = [], [], []

    for center in centers:
        patch = cv2.getRectSubPix(highpass, (patch_size, patch_size), tuple(center))
        patch = patch - patch.mean()
        singular_values = np.linalg.svd(patch, compute_uv=False)
        norm = float(np.linalg.norm(singular_values))
        contrasts.append(norm / patch_size)
        ranks.append(float(singular_values.sum() / max(norm, 1e-12)))
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        xx, yy, xy = (
            float(np.sum(gx * gx)),
            float(np.sum(gy * gy)),
            float(np.sum(gx * gy)),
        )
        coherences.append(float(np.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-12)))

    contrasts = np.asarray(contrasts)
    supported = contrasts >= 0.005
    ranks = np.asarray(ranks)
    coherences = np.asarray(coherences)

    return {
        "centers_xy": centers,
        "patch_contrast_rms": contrasts,
        "patch_rank_ratio": ranks,
        "patch_gradient_coherence": coherences,
        "supported": supported,
        "rank_ratio": float(np.mean(ranks[supported])) if supported.any() else None,
        "gradient_coherence": (
            float(np.mean(coherences[supported])) if supported.any() else None
        ),
        "supported_fraction": float(supported.mean()),
    }


def compare_fixed_texture_support(reference, candidate):
    """Compare the same active patches and reject loss of their texture support.

    The reference is an experimental control or an initializer, never an implied
    ground-truth input for a complete scanner. Uniform contrast attenuation is
    reported separately because normalized rank is invariant to that change.
    """
    if not np.array_equal(reference["centers_xy"], candidate["centers_xy"]):
        raise ValueError("Candidates must use the same fixed texture patches")

    active = reference["supported"]

    if not active.any():
        raise ValueError("Reference has no usable texture patches")

    ratios = (
        candidate["patch_contrast_rms"][active]
        / reference["patch_contrast_rms"][active]
    )
    valid = bool(candidate["supported"][active].all() and np.all(ratios >= 0.75))

    return {
        "contrast_guard_passed": valid,
        "minimum_contrast_ratio": float(ratios.min()),
        "median_contrast_ratio": float(np.median(ratios)),
        "rank_delta": float(
            np.mean(
                candidate["patch_rank_ratio"][active]
                - reference["patch_rank_ratio"][active]
            )
        ),
        "coherence_delta": float(
            np.mean(
                candidate["patch_gradient_coherence"][active]
                - reference["patch_gradient_coherence"][active]
            )
        ),
        "fixed_patch_count": int(active.sum()),
    }
