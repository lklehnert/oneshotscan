"""Observed, cross-fitted ink-line curvature correction in a fixed page chart.

This is a reference-free residual hypothesis, not physical shape recovery.
Only coordinate maps are composed; deliverable RGB must be sampled from the
unchanged original photograph, never from the analysis rendering.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from oneshotscan.geometry.boundary_refinement import cell_jacobians
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.raw_scan import render_raw, sample_grid


@dataclass(frozen=True)
class LineBundleConfig:
    analysis_long_edge: int = 1000
    background_sigma_px: float = 9.0
    minimum_ink_contrast: float = 0.025
    strip_count: int = 37
    strip_fraction: float = 0.10
    ridge_sigma_px: float = 1.2
    minimum_prominence: float = 0.025
    peak_distance_px: int = 5
    maximum_tracking_error_px: float = 6.0
    maximum_missed_strips: int = 2
    minimum_track_points: int = 12
    minimum_track_span: float = 0.28
    minimum_lines: int = 6
    minimum_vertical_coverage: float = 0.30
    ridge_penalty: float = 0.01
    irls_rounds: int = 6
    huber_px: float = 1.5
    minimum_curvature_rms_px: float = 0.7
    minimum_crossfit_reduction: float = 0.20
    minimum_line_improvement_px: float = 0.15
    maximum_chart_displacement: float = 0.03
    minimum_chart_increment_ratio: float = 0.50
    minimum_cell_jacobian_ratio: float = 0.50
    minimum_source_displacement_px: float = 0.25
    inversion_steps: int = 32

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "analysis_long_edge", "strip_count", "peak_distance_px",
            "maximum_missed_strips", "minimum_track_points", "minimum_lines",
            "irls_rounds", "inversion_steps",
        ):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if self.minimum_lines < 6 or self.strip_count < self.minimum_track_points:
            raise ValueError("Cross-fitting needs six lines and enough strips")
        if not 64 <= self.analysis_long_edge <= 2048:
            raise ValueError("Analysis long edge must be in [64, 2048]")
        for name in (
            "strip_fraction", "minimum_track_span", "minimum_vertical_coverage",
            "minimum_crossfit_reduction", "maximum_chart_displacement",
            "minimum_chart_increment_ratio", "minimum_cell_jacobian_ratio",
        ):
            if getattr(self, name) >= 1:
                raise ValueError(f"{name} must be less than one")


@dataclass(frozen=True)
class LineBundleResult:
    xy: np.ndarray
    diagnostics: dict
    tracks: tuple
    coefficients: tuple


def uv_lattice(shape):
    u, v = np.meshgrid(np.linspace(0, 1, shape[1]), np.linspace(0, 1, shape[0]))
    return np.stack((u, v), axis=-1)


def rotate_uv(uv, turns):
    """Material coordinates matching np.rot90 on an analysis image."""
    result = np.asarray(uv, dtype=np.float64).copy()
    for _ in range(turns % 4):
        result = np.stack((result[..., 1], 1 - result[..., 0]), axis=-1)
    return result


def field_basis(uv):
    """Twelve smooth basis functions, each zero on all four chart edges."""
    uv = np.asarray(uv, dtype=np.float64)
    x, y = uv[..., 0], uv[..., 1]
    horizontal = np.stack([4 * x * (1 - x) * (2 * x - 1) ** i for i in range(4)], -1)
    vertical = np.stack([4 * y * (1 - y) * (2 * y - 1) ** j for j in range(3)], -1)
    return (horizontal[..., :, None] * vertical[..., None, :]).reshape(uv.shape[:-1] + (12,))


def field_values(uv, coefficients):
    return field_basis(uv) @ np.asarray(coefficients)


def extract_line_tracks(rgb, supported, config):
    """Track dark-ink density ridges, not learned directions or OCR text."""
    gray = np.asarray(rgb) @ np.array([0.2126, 0.7152, 0.0722])
    background = gaussian_filter(gray, config.background_sigma_px)
    ink = np.clip((background - gray - config.minimum_ink_contrast) / 0.25, 0, 1)
    ink[~supported] = 0
    height, width = gray.shape
    ink[:max(2, int(0.03 * height))] = 0
    ink[-max(2, int(0.03 * height)):] = 0
    half_width = max(2, round(width * config.strip_fraction / 2))
    active, finished = [], []
    for column, x in enumerate(np.linspace(0.05, 0.95, config.strip_count)):
        center = round(x * (width - 1))
        profile = ink[:, max(0, center - half_width):min(width, center + half_width + 1)].mean(1)
        profile = gaussian_filter1d(profile, config.ridge_sigma_px)
        peaks = find_peaks(profile, prominence=config.minimum_prominence,
                           distance=config.peak_distance_px)[0]
        positions = peaks.astype(float)
        for index, peak in enumerate(peaks):
            if 0 < peak < height - 1:
                curvature = profile[peak - 1] - 2 * profile[peak] + profile[peak + 1]
                if curvature < -1e-8:
                    positions[index] += np.clip(
                        0.5 * (profile[peak - 1] - profile[peak + 1]) / curvature, -0.5, 0.5
                    )
        live = []
        for track in active:
            if column - track[-1][0] > config.maximum_missed_strips + 1:
                finished.append(track)
            else:
                live.append(track)
        active = live
        used = set()
        if active and len(positions):
            predicted = []
            for track in active:
                delta = 0.0
                if len(track) > 1:
                    delta = (track[-1][2] - track[-2][2]) / (track[-1][0] - track[-2][0])
                predicted.append(track[-1][2] + np.clip(delta, -2, 2) * (column - track[-1][0]))
            cost = np.abs(np.asarray(predicted)[:, None] - positions[None, :])
            rows, columns = linear_sum_assignment(cost)
            for row, candidate in zip(rows, columns):
                if cost[row, candidate] <= config.maximum_tracking_error_px:
                    active[row].append((column, x, positions[candidate]))
                    used.add(int(candidate))
        active.extend([[(column, x, y)] for index, y in enumerate(positions) if index not in used])
    finished.extend(active)
    tracks = []
    for track in finished:
        if len(track) < config.minimum_track_points:
            continue
        points = np.asarray([[x, y / (height - 1)] for _, x, y in track])
        if np.ptp(points[:, 0]) >= config.minimum_track_span:
            tracks.append(points)
    return tuple(sorted(tracks, key=lambda points: np.median(points[:, 1])))


def _remove_line(values, x, weights=None):
    """Eliminate each track's own straight-line intercept and slope."""
    nuisance = np.column_stack((np.ones(len(x)), x))
    root = np.ones(len(x)) if weights is None else np.sqrt(weights)
    fitted = np.linalg.lstsq(nuisance * root[:, None],
                            values * root[:, None], rcond=None)[0]
    return values - nuisance @ fitted


def fit_line_field(tracks, height, config):
    """Line-balanced robust bundle fit, with no desired per-line spacing."""
    weights = [np.ones(len(track)) for track in tracks]
    coefficients = np.zeros(12)
    penalties = np.outer([1, 2, 4, 8], [1, 2, 4]).ravel() ** 2
    for _ in range(config.irls_rounds):
        matrices, targets, balance = [], [], []
        for track, weight in zip(tracks, weights):
            matrices.append(_remove_line(field_basis(track), track[:, 0], weight))
            targets.append(_remove_line(track[:, 1:2], track[:, 0], weight)[:, 0])
            balance.append(weight / len(track))
        matrix, target, weight = np.concatenate(matrices), np.concatenate(targets), np.concatenate(balance)
        system = matrix.T @ (weight[:, None] * matrix)
        system += config.ridge_penalty * np.diag(penalties)
        coefficients = np.linalg.solve(system, matrix.T @ (weight * target))
        weights = []
        for track in tracks:
            corrected = track[:, 1] - field_values(track, coefficients)
            residual = _remove_line(corrected[:, None], track[:, 0])[:, 0] * (height - 1)
            weights.append(np.minimum(1, config.huber_px / np.maximum(np.abs(residual), 1e-8)))
    return coefficients


def line_curvature_rms(tracks, height, coefficients=None):
    values = []
    for track in tracks:
        y = track[:, 1].copy()
        if coefficients is not None:
            y -= field_values(track, coefficients)
        residual = _remove_line(y[:, None], track[:, 0])[:, 0] * (height - 1)
        values.append(float(np.sqrt(np.mean(residual ** 2))))
    return np.asarray(values)


def assess_axis(tracks, height, config):
    diagnostic = {"lines": len(tracks), "accepted": False}
    if len(tracks) < config.minimum_lines:
        return None, {**diagnostic, "reason": "too few observed line tracks"}
    coverage = float(np.ptp([np.median(track[:, 1]) for track in tracks]))
    diagnostic["vertical_coverage"] = coverage
    if coverage < config.minimum_vertical_coverage:
        return None, {**diagnostic, "reason": "insufficient spatial line coverage"}
    baseline = line_curvature_rms(tracks, height)
    diagnostic["baseline_rms_analysis_px"] = float(np.sqrt(np.mean(baseline ** 2)))
    if diagnostic["baseline_rms_analysis_px"] < config.minimum_curvature_rms_px:
        return None, {**diagnostic, "reason": "observed lines are already sufficiently straight"}
    checks = []
    for fold in range(2):
        training = tracks[fold::2]
        validation = tracks[1 - fold::2]
        coefficients = fit_line_field(training, height, config)
        before = line_curvature_rms(validation, height)
        after = line_curvature_rms(validation, height, coefficients)
        before_squared = float(np.mean(before ** 2))
        reduction = (1 - float(np.sqrt(np.mean(after ** 2) / before_squared))
                     if before_squared > 1e-12 else 0.0)
        improvement = float(np.median(before - after))
        checks.append({"relative_rms_reduction": reduction,
                       "median_line_improvement_analysis_px": improvement})
    diagnostic["crossfit"] = checks
    if any(not np.isfinite(list(check.values())).all()
           or check["relative_rms_reduction"] < config.minimum_crossfit_reduction
           or check["median_line_improvement_analysis_px"] < config.minimum_line_improvement_px
           for check in checks):
        return None, {**diagnostic, "reason": "whole-line cross-fit does not predict shared curvature"}
    coefficients = fit_line_field(tracks, height, config)
    dense = uv_lattice((129, 97))
    displacement = field_values(dense, coefficients)
    diagnostic["maximum_chart_displacement"] = float(np.abs(displacement).max())
    forward = dense[..., 1] - displacement
    minimum_increment = float(np.diff(forward, axis=0).min() * 128)
    diagnostic["minimum_forward_increment_ratio"] = minimum_increment
    if (diagnostic["maximum_chart_displacement"] > config.maximum_chart_displacement
            or minimum_increment < config.minimum_chart_increment_ratio):
        return None, {**diagnostic, "reason": "fitted field exceeds chart trust region"}
    return coefficients, {**diagnostic, "accepted": True, "reason": "cross-fitted shared line curvature"}


def backward_chart(uv, coefficients, turns, config):
    """Invert monotone y' = y - f(x,y) and undo the analysis quarter turn."""
    oriented = rotate_uv(uv, turns)
    lower, upper = np.zeros(oriented.shape[:-1]), np.ones(oriented.shape[:-1])
    query = oriented.copy()
    for _ in range(config.inversion_steps):
        middle = 0.5 * (lower + upper)
        query[..., 1] = middle
        mapped = middle - field_values(query, coefficients)
        below = mapped < oriented[..., 1]
        lower = np.where(below, middle, lower)
        upper = np.where(below, upper, middle)
    query[..., 1] = 0.5 * (lower + upper)
    boundary = ((oriented <= 0) | (oriented >= 1)).any(axis=-1)
    query[boundary] = oriented[boundary]
    return rotate_uv(query, -turns)


def refine_line_bundle(photo, xy, output_hw, *, config=LineBundleConfig()):
    """Return a safe endpoint grid, or exactly retain the supplied coordinates."""
    photo = as_float_image(photo, copy=False)
    if photo.ndim != 3 or photo.shape[-1] != 3:
        raise ValueError("Line refinement requires ordinary RGB")
    original = np.asarray(xy).copy()
    before = cell_jacobians(original)
    if before.min() <= 1e-8:
        raise ValueError("The starting grid is folded, mirrored or degenerate")
    if np.prod(original.shape[:2]) > 10000:
        raise ValueError("Experimental grid node limit exceeded")
    output_hw = np.asarray(output_hw)
    if output_hw.shape != (2,) or not np.isfinite(output_hw).all() or output_hw.min() < 2:
        raise ValueError("Expected a finite output height/width pair")
    analysis_hw = np.maximum(32, np.rint(output_hw * config.analysis_long_edge / output_hw.max())).astype(int)
    analysis, supported = render_raw(photo, original, tuple(analysis_hw))
    all_tracks, models, axes = [], [], []
    for turns in (0, 1):
        rgb = np.rot90(analysis, turns)
        tracks = extract_line_tracks(rgb, np.rot90(supported, turns), config)
        model, diagnostic = assess_axis(tracks, rgb.shape[0], config)
        all_tracks.append(tracks)
        models.append(model)
        axes.append(diagnostic)
    diagnostics = {
        "method": "raw-v3-cross-fitted-observed-line-bundle",
        "status": "unchanged", "config": asdict(config), "axes": axes,
        "analysis_hw": analysis_hw.tolist(), "rgb_modified": False,
        "reference_inputs": False, "minimum_input_cell_jacobian": float(before.min()),
    }

    def fallback(reason):
        diagnostics["reason"] = reason
        return LineBundleResult(original, diagnostics, tuple(all_tracks), tuple(models))

    if all(model is None for model in models):
        return fallback("no axis passed independent whole-line image-confidence checks")
    chart = uv_lattice(original.shape[:2])
    for turns, model in enumerate(models):
        if model is not None:
            chart = backward_chart(chart, model, turns, config)
    candidate = sample_grid(original, chart)
    # These nodes must be identical, not merely numerically close after inversion.
    candidate[0], candidate[-1] = original[0], original[-1]
    candidate[:, 0], candidate[:, -1] = original[:, 0], original[:, -1]
    if not np.isfinite(candidate).all():
        return fallback("composed map is nonfinite")
    movement = float(np.linalg.norm(candidate - original, axis=-1).max())
    if movement < config.minimum_source_displacement_px:
        return fallback("correction is below source-pixel dead band")
    after = cell_jacobians(candidate)
    ratio = float(np.min(after / before))
    if after.min() <= 1e-8 or ratio < config.minimum_cell_jacobian_ratio:
        return fallback("composed map fails the positive-Jacobian trust guard")
    limit = np.array([photo.shape[1] - 1, photo.shape[0] - 1])
    old_inside = ((original >= 0) & (original <= limit)).all(axis=-1)
    new_inside = ((candidate >= 0) & (candidate <= limit)).all(axis=-1)
    if np.any(old_inside & ~new_inside):
        return fallback("composed map loses previously source-supported nodes")
    diagnostics.update(status="refined", reason="observed line bundle passed cross-fit and map guards",
                       maximum_source_displacement_px=movement,
                       minimum_output_cell_jacobian=float(after.min()),
                       minimum_cell_jacobian_ratio=ratio)
    return LineBundleResult(candidate, diagnostics, tuple(all_tracks), tuple(models))
