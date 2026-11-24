"""Source-only relative light fit using a frozen geometry model's normals."""

import cv2
import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear


def _paper_cells(raw, support, *, cells=36):
    """An upper envelope sampled uniformly in document coordinates."""
    h, w = support.shape
    sy, sx = (np.linspace(0, n, min(cells, n) + 1, dtype=int) for n in (h, w))
    rgb = srgb_to_linear(raw)
    brightness = rgb.mean(axis=-1)
    chroma = np.ptp(raw, axis=-1)
    eligible = support & (brightness > 0.025) & (raw.max(axis=-1) < 0.995)
    eligible &= chroma < 0.23
    values = np.full((len(sy) - 1, len(sx) - 1, 3), np.nan, dtype=np.float64)
    for i, (top, bottom) in enumerate(zip(sy[:-1], sy[1:], strict=True)):
        for j, (left, right) in enumerate(zip(sx[:-1], sx[1:], strict=True)):
            region = (slice(top, bottom), slice(left, right))
            observed = eligible[region]
            if observed.mean() < 0.25:
                continue

            light = brightness[region][observed]
            threshold = np.quantile(light, 0.78)
            selected = rgb[region][observed][light >= threshold]
            values[i, j] = np.log(np.maximum(np.median(selected, axis=0), 0.01))

    return values


def _fit(design, labels, ridge):
    """Asymmetric Huber fit resists blocks of darker print."""
    ridge = np.diag(ridge) * len(labels)
    weight = np.ones(len(labels), dtype=np.float64)
    for _ in range(8):
        weighted = design.T * weight
        coef = np.linalg.solve(weighted @ design + ridge, weighted @ labels)
        residual = (labels - design @ coef).mean(axis=-1)
        weight = np.minimum(1, 0.13 / np.maximum(np.abs(residual), 1e-5))
        weight *= np.where(residual >= 0, 1, 0.42)

    return coef


def _design(normals):
    h, w = normals.shape[:2]
    u, v = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    base = np.stack((np.ones_like(u), u, v), axis=-1)
    shape = np.concatenate((base, normals[..., :2], normals[..., 2:3] - 1), axis=-1)
    return base, shape


def fit_normal_fields(raw, support, normals):
    """Fit and compare a plane vs a plane plus shape at fixed held-out cells.

    Normals are aligned to the raw V4 material coordinates, not RGB pixels in
    the scene. The fitted coefficients are not a physical light direction.
    """
    if normals.shape != raw.shape or support.shape != raw.shape[:2]:
        raise ValueError("Raw, support and normals must share the scan raster")

    fields = {arm: np.zeros_like(raw) for arm in ("plane", "normal", "normal-gated")}
    diagnostics = {"normal_used": False}
    if not np.isfinite(normals).all() or not support.any():
        return fields, diagnostics

    cells = _paper_cells(raw, support)
    sampled_normals = cv2.resize(
        normals, cells.shape[1::-1], interpolation=cv2.INTER_AREA
    )
    plane, geometry = _design(sampled_normals)
    usable = np.isfinite(cells).all(axis=-1)
    diagnostics["paper_cells"] = int(usable.sum())
    if usable.sum() < 80:
        return fields, diagnostics

    rows, cols = np.indices(usable.shape)
    fold = ((rows // 3) % 2) * 2 + (cols // 3) % 2
    if any(np.count_nonzero((fold == k) & usable) < 10 for k in range(4)):
        return fields, diagnostics

    full_design = _design(normals)
    errors = {}
    parameters = (1e-6, 0.015, 0.015, 0.035, 0.035, 0.035)
    for name, features, full in zip(
        ("plane", "normal"), (plane, geometry), full_design, strict=True
    ):
        regularizer = parameters[: features.shape[-1]]
        split_errors = []
        for k in range(4):
            train = (fold != k) & usable
            test = (fold == k) & usable
            coef = _fit(features[train], cells[train], regularizer)
            split_errors.append(
                float(np.abs(features[test] @ coef - cells[test]).mean())
            )

        coef = _fit(features[usable], cells[usable], regularizer)
        field = full @ coef
        level = np.percentile(field[support], 92, axis=0)
        fields[name] = np.float32(np.clip(level - field, 0, np.log(4)))
        errors[name] = split_errors

    plane_error, normal_error = (np.asarray(errors[k]) for k in ("plane", "normal"))
    improvement = plane_error - normal_error
    use_normal = improvement.mean() > max(0.008, 0.09 * plane_error.mean())
    use_normal &= (improvement > 0).sum() >= 3
    fields["normal-gated"] = fields["normal" if use_normal else "plane"]
    diagnostics.update(errors=errors, normal_used=bool(use_normal))
    return fields, diagnostics
