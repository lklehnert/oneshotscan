"""Explicit detector, OCR, image-similarity, and line-straightness metrics."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment


def detection_metrics(
    predicted_xy: NDArray,
    confidence: NDArray,
    target_xy: NDArray,
    visible: NDArray,
    *,
    threshold: float = 0.5,
    tolerance_px: float = 3.0,
    matching_radius_px: float = 5.0,
    calibration_bins: int = 10,
) -> dict:
    predicted_xy = np.asarray(predicted_xy, dtype=float)
    target_xy = np.asarray(target_xy, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    visible = np.asarray(visible, dtype=bool)
    count = len(target_xy)

    if predicted_xy.shape != (count, 2) or target_xy.shape != (count, 2):
        raise ValueError(
            "Predicted and target coordinates must have equal (N, 2) shapes"
        )

    if confidence.shape != (count,) or visible.shape != (count,):
        raise ValueError(
            "Visibility and confidence must have one entry per nominal node"
        )

    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Confidence must be finite and lie in [0, 1]")

    if (
        not 0.0 <= threshold <= 1.0
        or min(tolerance_px, matching_radius_px) <= 0.0
        or calibration_bins < 1
    ):
        raise ValueError("Invalid detector metric thresholds")

    finite = np.isfinite(predicted_xy).all(axis=-1)
    target_finite = np.isfinite(target_xy).all(axis=-1)
    accepted = finite & (confidence >= threshold)
    error = np.linalg.norm(predicted_xy - target_xy, axis=-1)
    correct = finite & visible & target_finite & (error <= tolerance_px)
    accepted_visible = accepted & visible & target_finite
    localized = correct & accepted
    spatial_matches = 0
    index_errors = 0
    prediction_indices = np.flatnonzero(accepted)
    target_indices = np.flatnonzero(visible & target_finite)

    if len(prediction_indices) and len(target_indices):
        distance = np.linalg.norm(
            predicted_xy[prediction_indices, None] - target_xy[target_indices][None],
            axis=-1,
        )
        # Dummy assignments make unmatched nodes explicit instead of forcing them
        # onto a distant true point and corrupting index-error statistics.
        penalty = max(matching_radius_px, 1.0) * (len(prediction_indices) + 1)
        cost = np.where(distance <= matching_radius_px, distance, penalty)
        dummy = np.full((len(prediction_indices), len(prediction_indices)), penalty)
        first, second = linear_sum_assignment(np.concatenate((cost, dummy), axis=1))

        for prediction_local, target_local in zip(first, second, strict=True):
            if target_local >= len(target_indices):
                continue

            if distance[prediction_local, target_local] > matching_radius_px:
                continue

            spatial_matches += 1
            index_errors += int(
                prediction_indices[prediction_local] != target_indices[target_local]
            )

    calibration_error = 0.0
    success = correct.astype(float)

    for index in range(calibration_bins):
        lower = index / calibration_bins
        upper = (index + 1) / calibration_bins
        selected = (confidence >= lower) & (
            confidence <= upper if index == calibration_bins - 1 else confidence < upper
        )

        if selected.any():
            calibration_error += float(selected.mean()) * abs(
                float(confidence[selected].mean()) - float(success[selected].mean())
            )

    observed_errors = error[accepted_visible]
    occluded = ~visible & target_finite
    result = {
        "nodes": count,
        "visible_nodes": int(visible.sum()),
        "accepted_nodes": int(accepted.sum()),
        "localization_median_px": (
            float(np.median(observed_errors)) if len(observed_errors) else None
        ),
        "localization_p95_px": (
            float(np.quantile(observed_errors, 0.95)) if len(observed_errors) else None
        ),
        "visible_recall_at_tolerance": (
            float(localized.sum() / visible.sum()) if visible.any() else None
        ),
        "precision_at_tolerance": (
            float(localized.sum() / accepted.sum()) if accepted.any() else None
        ),
        "spatially_matched_nodes": spatial_matches,
        "index_errors": index_errors,
        "index_error_rate_among_spatial_matches": (
            index_errors / spatial_matches if spatial_matches else None
        ),
        "occluded_coordinate_guess_rate": (
            float(
                (accepted & occluded & (error <= tolerance_px)).sum() / occluded.sum()
            )
            if occluded.any()
            else None
        ),
        "brier_score": float(np.mean((confidence - success) ** 2)) if count else None,
        "expected_calibration_error": calibration_error if count else None,
        "threshold": threshold,
        "tolerance_px": tolerance_px,
    }
    return result


def edit_distance(reference: str, hypothesis: str) -> int:
    """Unicode code-point Levenshtein distance, without silent normalization."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous = list(range(len(hypothesis) + 1))

    for row, first in enumerate(reference, 1):
        current = [row]

        for column, second in enumerate(hypothesis, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + int(first != second),
                )
            )

        previous = current

    return previous[-1]


def ocr_metrics(reference: str, hypothesis: str) -> dict:
    distance = edit_distance(reference, hypothesis)
    character_error_rate = distance / len(reference) if reference else None

    if not reference and not hypothesis:
        character_error_rate = 0.0

    return {
        "edit_distance": distance,
        "character_error_rate": character_error_rate,
        "reference_codepoints": len(reference),
        "normalization": "none",
    }


def line_straightness(lines: list[NDArray], direction: str) -> float | None:
    """Mean perpendicular coordinate standard deviation, in output pixels."""
    if direction not in {"horizontal", "vertical"}:
        raise ValueError("Direction must be horizontal or vertical")

    perpendicular = 1 if direction == "horizontal" else 0
    deviations = []

    for line in lines:
        points = np.asarray(line, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("Each line must contain at least two x,y points")

        if not np.isfinite(points).all():
            raise ValueError("Line coordinates must be finite")

        deviations.append(float(np.std(points[:, perpendicular])))

    return float(np.mean(deviations)) if deviations else None


def ms_ssim(first: NDArray, second: NDArray) -> float:
    """Five-scale Wang-style MS-SSIM; not a clone of the MATLAB benchmark code."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)

    if first.shape != second.shape or first.ndim not in {2, 3}:
        raise ValueError("MS-SSIM needs matching grayscale or channel-last images")

    if min(first.shape[:2]) < 176:
        raise ValueError(
            "Five-scale MS-SSIM needs images at least 176 pixels wide and high"
        )

    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("MS-SSIM needs finite image values")

    if np.any((first < 0) | (first > 1)) or np.any((second < 0) | (second > 1)):
        raise ValueError("MS-SSIM uses the fixed data range [0, 1]")

    if first.ndim == 2:
        first = first[..., None]
        second = second[..., None]

    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    contrast_scores = []
    final_ssim = np.ones(first.shape[-1])

    for scale in range(5):
        mean_first = gaussian_filter(first, sigma=(1.5, 1.5, 0.0), truncate=10.0 / 3.0)
        mean_second = gaussian_filter(
            second, sigma=(1.5, 1.5, 0.0), truncate=10.0 / 3.0
        )
        variance_first = (
            gaussian_filter(first**2, sigma=(1.5, 1.5, 0.0), truncate=10.0 / 3.0)
            - mean_first**2
        )
        variance_second = (
            gaussian_filter(second**2, sigma=(1.5, 1.5, 0.0), truncate=10.0 / 3.0)
            - mean_second**2
        )
        covariance = (
            gaussian_filter(first * second, sigma=(1.5, 1.5, 0.0), truncate=10.0 / 3.0)
            - mean_first * mean_second
        )
        luminance = (2.0 * mean_first * mean_second + 0.01**2) / (
            mean_first**2 + mean_second**2 + 0.01**2
        )
        contrast = (2.0 * covariance + 0.03**2) / (
            variance_first + variance_second + 0.03**2
        )
        interior = np.s_[5:-5, 5:-5]
        contrast_scores.append(np.mean(contrast[interior], axis=(0, 1)))
        final_ssim = np.mean((luminance * contrast)[interior], axis=(0, 1))

        if scale < 4:
            height = first.shape[0] // 2 * 2
            width = first.shape[1] // 2 * 2
            first = (
                first[:height, :width]
                .reshape(height // 2, 2, width // 2, 2, -1)
                .mean(axis=(1, 3))
            )
            second = (
                second[:height, :width]
                .reshape(height // 2, 2, width // 2, 2, -1)
                .mean(axis=(1, 3))
            )

    powered = np.maximum(np.stack(contrast_scores[:-1]), 1e-8) ** weights[:-1, None]
    score = np.prod(powered, axis=0) * np.maximum(final_ssim, 1e-8) ** weights[-1]
    return float(np.mean(score))
