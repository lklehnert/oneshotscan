"""Annotation-only fold signals for ROI supervision and development scoring."""

import cv2
import numpy as np


def surface_fold_angles(xyz):
    """Return local normal-turn angles in radians on a material-coordinate mesh."""
    xyz = np.asarray(xyz, dtype=np.float64)

    if xyz.ndim != 3 or xyz.shape[-1] != 3 or min(xyz.shape[:2]) < 3:
        raise ValueError("Fold annotations require an HxWx3 surface mesh")

    if not np.isfinite(xyz).all():
        raise ValueError("Fold annotations require finite world coordinates")

    down, right = np.gradient(xyz, axis=(0, 1))
    normal = np.cross(right, down)
    lengths = np.linalg.norm(normal, axis=-1, keepdims=True)

    if (lengths <= 1e-12).any():
        raise ValueError("Fold annotations require nondegenerate surface tangents")

    normal = normal / lengths
    angles = np.zeros(xyz.shape[:2], dtype=np.float64)

    for axis in (0, 1):
        difference = np.diff(normal, axis=axis)
        chord = np.linalg.norm(difference, axis=-1)
        turn = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
        before = [slice(None), slice(None)]
        after = [slice(None), slice(None)]
        before[axis] = slice(None, -1)
        after[axis] = slice(1, None)
        angles[tuple(before)] = np.maximum(angles[tuple(before)], turn)
        angles[tuple(after)] = np.maximum(angles[tuple(after)], turn)

    return angles.astype(np.float32)


def project_fold_angles(xyz, material_uv, support):
    """Project training/scoring annotations; this function is absent at inference."""
    uv = np.asarray(material_uv, dtype=np.float32)
    support = np.asarray(support, dtype=bool)

    if (
        uv.ndim != 3
        or uv.shape[-1] != 2
        or uv.shape[:2] != support.shape
        or not np.isfinite(uv).all()
    ):
        raise ValueError("Fold projection requires finite image-space UV labels")

    field = surface_fold_angles(xyz)
    height, width = field.shape
    projected = cv2.remap(
        field,
        np.ascontiguousarray(uv[..., 0] * (width - 1)),
        np.ascontiguousarray(uv[..., 1] * (height - 1)),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    inside = ((uv >= 0) & (uv <= 1)).all(axis=-1)
    return np.where(support & inside, projected, 0).astype(np.float32)


def fold_importance_target(material_uv, support, mask, xyz):
    """Emphasize physical normal changes without heating a planar perspective warp."""
    mask = np.asarray(mask, dtype=bool)
    support = np.asarray(support, dtype=bool)

    if support.shape != mask.shape:
        raise ValueError("Fold supervision support and mask must share dimensions")

    valid = cv2.erode(
        (support & mask).astype(np.uint8), np.ones((5, 5), np.uint8)
    ).astype(bool)
    angles = project_fold_angles(xyz, material_uv, valid)
    signal = np.maximum(angles - np.deg2rad(1), 0) ** 2
    smooth = cv2.GaussianBlur(signal, (5, 5), 1.0)
    smooth[~valid] = 0
    scale = float(np.quantile(smooth[valid], 0.997)) if valid.any() else 0.0
    density = np.full(mask.shape, 1e-4, dtype=np.float32)

    if scale > 1e-12:
        density += np.clip(smooth / scale, 0, 1)

    density[~mask] = 0
    return density, valid
