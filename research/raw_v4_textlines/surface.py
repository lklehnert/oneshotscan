"""Boundary-zero spline fields fitted to line curvature, not recognized text."""

import numpy as np
from scipy.interpolate import BSpline


NX, NY = 9, 13


def basis(uv):
    """77 interior tensor-product coefficients; all four boundaries stay zero."""
    uv = np.asarray(uv, dtype=float)
    if uv.shape[-1:] != (2,) or not np.isfinite(uv).all():
        raise ValueError("Expected finite material coordinates")

    def axis(values, count):
        knots = np.r_[np.zeros(4), np.linspace(0, 1, count - 2)[1:-1], np.ones(4)]
        return BSpline.design_matrix(np.clip(values, 0, 1), knots, 3).toarray()[:, 1:-1]

    flat = uv.reshape(-1, 2)
    horizontal = axis(flat[:, 0], NX)
    vertical = axis(flat[:, 1], NY)
    return np.einsum("ni,nj->nij", vertical, horizontal).reshape(len(flat), -1)


def roughness():
    """Second coefficient differences, with fixed zero coefficients at edges."""
    interior = np.zeros((NY, NX), bool)
    interior[1:-1, 1:-1] = True
    embedding = np.eye(NY * NX)[:, interior.ravel()].reshape(NY, NX, -1)
    horizontal = np.diff(embedding, n=2, axis=1).reshape(-1, interior.sum())
    vertical = np.diff(embedding, n=2, axis=0).reshape(-1, interior.sum())
    return np.concatenate([horizontal, vertical])


def remove_line_affines(values, uv, groups):
    """Each printed line retains its own free intercept and slope."""
    result = np.asarray(values, dtype=float).copy()
    for group in np.unique(groups):
        selected = groups == group
        nuisance = np.column_stack([np.ones(selected.sum()), uv[selected, 0]])
        fitted = nuisance @ np.linalg.lstsq(nuisance, result[selected], rcond=None)[0]
        result[selected] -= fitted

    return result


def fit_surface(uv, baseline_y, groups):
    """Eight fixed Huber IRLS iterations with curvature and ridge penalties."""
    design = remove_line_affines(basis(uv), uv, groups)
    target = remove_line_affines(baseline_y, uv, groups)
    curvature = roughness()
    penalty = 0.5 * curvature.T @ curvature + 0.005 * np.eye(design.shape[1])
    weights = np.ones(len(uv))
    coefficients = np.zeros(design.shape[1])
    for _ in range(8):
        weighted = design * weights[:, None]
        coefficients = np.linalg.solve(
            design.T @ weighted + penalty, weighted.T @ target
        )
        residual = target - design @ coefficients
        weights = 1 / np.maximum(1, np.abs(residual))

    return coefficients


def line_error(uv, baseline_y, groups, coefficients=None):
    values = baseline_y.copy()
    if coefficients is not None:
        values -= basis(uv) @ coefficients

    residual = remove_line_affines(values, uv, groups)
    # Clipping limits isolated descenders/outliers, not observations retained.
    return float(np.sqrt(np.mean(np.minimum(residual**2, 16))))


def crossfit(uv, baseline_y, groups):
    """Alternate spatially ordered WHOLE lines; no word from a held line fits."""
    order = sorted(
        np.unique(groups), key=lambda group: float(np.median(uv[groups == group, 1]))
    )
    first_half = np.isin(groups, order[::2])
    records = []
    for training in (first_half, ~first_half):
        held = ~training
        coefficients = fit_surface(uv[training], baseline_y[training], groups[training])
        before = line_error(uv[held], baseline_y[held], groups[held])
        after = line_error(uv[held], baseline_y[held], groups[held], coefficients)
        records.append({"before_px": before, "after_px": after})

    accepted = all(
        row["before_px"] >= 1 and row["after_px"] <= 0.9 * row["before_px"]
        for row in records
    )
    return accepted, records
