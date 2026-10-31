"""Antialiased source-pixel patch sampling through a candidate material chart."""

import numpy as np

from oneshotscan.geometry.resample import bilinear_samples


def material_patch_coordinates(center, span, aspect, *, side=24, supersampling=3):
    center = np.asarray(center, dtype=np.float64)

    if (
        center.shape != (2,)
        or not np.isfinite(center).all()
        or not np.isfinite(span)
        or not 0 < span <= 1
        or not np.isfinite(aspect)
        or aspect <= 0
        or not isinstance(side, int)
        or side < 2
        or not isinstance(supersampling, int)
        or supersampling < 1
    ):
        raise ValueError("Material patches require a finite center and positive sizes")

    count = side * supersampling
    offsets = (np.arange(count, dtype=np.float64) + 0.5) / count - 0.5
    v, u = np.meshgrid(offsets * span * aspect, offsets * span, indexing="ij")
    return np.stack((u, v), axis=-1) + center


def smooth_source_displacement(material, amplitude, mode):
    """Return a fixed smooth source displacement with amplitude upper bound.

    This diagnostic defines its errors in source pixels. It is not an estimate
    from RGB and must never enter a qualifying scanner as an annotation input.
    """
    if not np.isfinite(amplitude) or amplitude < 0 or mode not in range(6):
        raise ValueError("Perturbations require nonnegative amplitude and mode 0..5")

    u, v = material[..., 0], material[..., 1]
    envelope = np.sin(np.pi * u) * np.sin(np.pi * v)
    frequency = mode // 2 + 1
    wave = envelope * np.sin(frequency * np.pi * (u if mode % 2 else v))
    direction = np.array([1.0, 0.0] if mode % 2 else [0.0, 1.0])
    return amplitude * wave[..., None] * direction


def sample_material_patches(
    photo,
    source_grid,
    centers,
    span,
    aspect,
    *,
    side=24,
    supersampling=3,
    amplitude=0.0,
    mode=0,
):
    """Sample once from RGB and average fixed subpixel quadrature locations.

    All candidates use the same material support, pixel centers, interpolation
    count and quadrature rule. The map nodes span both complete material edges.
    Full bilinear support is required; unsupported patches return no score.
    """
    photo = np.asarray(photo)
    source_grid = np.asarray(source_grid, dtype=np.float64)

    if (
        photo.ndim != 3
        or photo.shape[-1] != 3
        or not np.isfinite(photo).all()
        or source_grid.ndim != 3
        or source_grid.shape[-1] != 2
        or min(source_grid.shape[:2]) < 2
        or not np.isfinite(source_grid).all()
    ):
        raise ValueError("Patch sampling requires finite RGB and a 2D source chart")

    centers = np.asarray(centers, dtype=np.float64)

    if centers.ndim != 2 or centers.shape[1] != 2 or not len(centers):
        raise ValueError("Patch centers require a nonempty (count, 2) array")

    material = np.stack(
        [
            material_patch_coordinates(
                center, span, aspect, side=side, supersampling=supersampling
            )
            for center in centers
        ]
    )
    material_support = ((material >= 0) & (material <= 1)).all(axis=-1)
    chart_xy = material * (np.asarray(source_grid.shape[1::-1]) - 1)
    source_xy, chart_support = bilinear_samples(source_grid, chart_xy)
    source_xy = source_xy + smooth_source_displacement(material, amplitude, mode)
    sampled, photo_support = bilinear_samples(photo, source_xy)
    supported = (material_support & chart_support & photo_support).all(axis=(1, 2))
    gray = sampled @ np.array([0.2126, 0.7152, 0.0722])
    averaged = gray.reshape(
        len(centers), side, supersampling, side, supersampling
    ).mean(axis=(2, 4))
    return [
        patch.astype(np.float32) if valid else None
        for patch, valid in zip(averaged, supported, strict=True)
    ]


def sample_material_patch(photo, source_grid, center, span, aspect, **kwargs):
    return sample_material_patches(
        photo, source_grid, np.asarray(center)[None], span, aspect, **kwargs
    )[0]
