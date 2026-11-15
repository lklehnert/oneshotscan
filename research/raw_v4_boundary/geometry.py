"""Explicit curved page borders, with an optional learned interior residual."""

import cv2
import numpy as np
from scipy.interpolate import BSpline

from oneshotscan.pipeline.raw_scan import check_grid, sample_grid
from research.raw_v3_projective.predictor import mask_quadrilateral


GRID_HW = (89, 61)


def unit_grid(shape):
    height, width = shape
    uu, vv = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
    return np.stack([uu, vv], axis=-1)


def perimeter(xy):
    """A clockwise walk, visiting every boundary node exactly once."""
    return np.concatenate([xy[0], xy[1:, -1], xy[-1, -2::-1], xy[-2:0:-1, 0]])


def mask_agreement(xy, mask):
    """Predicted-mask consistency, NOT an independent segmentation score."""
    mask = np.asarray(mask, dtype=np.uint8)
    if not np.any(mask):
        return {
            "sampled_paper_fraction": None,
            "predicted_paper_coverage": None,
            "mask_footprint_iou": None,
            "independent_ground_truth": False,
        }

    sampled = sample_grid(xy, unit_grid((256, 256)))
    on_paper = cv2.remap(
        mask,
        sampled[..., 0].astype(np.float32),
        sampled[..., 1].astype(np.float32),
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    footprint = np.zeros_like(mask)
    cv2.fillPoly(footprint, [np.rint(perimeter(sampled)).astype(np.int32)], 255)
    intersection = np.count_nonzero((footprint > 0) & (mask > 0))
    union = np.count_nonzero((footprint > 0) | (mask > 0))

    return {
        "sampled_paper_fraction": float(np.mean(on_paper > 0)),
        "predicted_paper_coverage": float(intersection / np.count_nonzero(mask)),
        "mask_footprint_iou": float(intersection / union),
        "independent_ground_truth": False,
    }


def fit_border(points, count):
    """Fixed endpoint-constrained cubic fit, parameterized by image arc length."""
    points = np.asarray(points, dtype=np.float64)
    distances = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if distances[-1] <= 0:
        raise ValueError("Degenerate contour arc")

    positions = distances / distances[-1]
    parameter = np.linspace(0, 1, 257)
    observed = np.column_stack(
        [np.interp(parameter, positions, points[:, axis]) for axis in range(2)]
    )
    knots = np.r_[np.zeros(4), np.arange(1, 14) / 14, np.ones(4)]
    basis = BSpline.design_matrix(parameter, knots, 3).toarray()[:, 1:-1]
    linear = (1 - parameter[:, None]) * points[0] + parameter[:, None] * points[-1]
    regularizer = np.diff(np.eye(basis.shape[1]), n=2, axis=0)
    design = np.vstack([basis, np.sqrt(0.001) * regularizer])
    target = np.vstack([observed - linear, np.zeros((len(regularizer), 2))])
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]

    parameter = np.linspace(0, 1, count)
    basis = BSpline.design_matrix(parameter, knots, 3).toarray()[:, 1:-1]
    fitted = (
        (1 - parameter[:, None]) * points[0]
        + parameter[:, None] * points[-1]
        + basis @ coefficients
    )
    fitted[0], fitted[-1] = points[0], points[-1]
    return fitted


def contour_borders(mask, anchor):
    """Find four ordered contour arcs; register only to a predicted chart."""
    quad = mask_quadrilateral(mask)
    anchor_corners = np.array(
        [anchor[0, 0], anchor[0, -1], anchor[-1, -1], anchor[-1, 0]]
    )
    candidates = [np.roll(quad, -turn, axis=0) for turn in range(4)]
    costs = [np.square(candidate - anchor_corners).sum() for candidate in candidates]
    quad = candidates[int(np.argmin(costs))]

    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour, oriented=True) < 0:
        contour = contour[::-1]

    contour = contour[:, 0].astype(np.float64)
    indices = np.square(contour[:, None] - quad[None]).sum(axis=-1).argmin(axis=0)
    lengths = (np.roll(indices, -1) - indices) % len(contour)
    if np.any(lengths == 0) or lengths.sum() != len(contour):
        raise ValueError("Contour corners do not form one ordered closed boundary")

    height, width = GRID_HW
    arcs = []
    for side, (start, length) in enumerate(zip(indices, lengths)):
        points = contour[(start + np.arange(length + 1)) % len(contour)]
        count = width if side % 2 == 0 else height
        arcs.append(fit_border(points, count))

    top, right, reverse_bottom, reverse_left = arcs
    return top, reverse_bottom[::-1], reverse_left[::-1], right


def coons_patch(top, bottom, left, right):
    """Transfinite interpolation of four mutually matching boundary curves."""
    top, bottom, left, right = [
        np.asarray(edge, dtype=np.float64) for edge in (top, bottom, left, right)
    ]
    if len(top) != len(bottom) or len(left) != len(right):
        raise ValueError("Opposing border sample counts differ")

    joints = (
        (top[0], left[0]),
        (top[-1], right[0]),
        (bottom[0], left[-1]),
        (bottom[-1], right[-1]),
    )
    if any(
        not np.allclose(first, second, atol=1e-8, rtol=0) for first, second in joints
    ):
        raise ValueError("Boundary curves do not share their four endpoints")

    uv = unit_grid((len(left), len(top)))
    uu, vv = uv[..., :1], uv[..., 1:]
    corners = (
        (1 - uu) * (1 - vv) * top[0]
        + uu * (1 - vv) * top[-1]
        + (1 - uu) * vv * bottom[0]
        + uu * vv * bottom[-1]
    )
    xy = (1 - vv) * top[None] + vv * bottom[None]
    xy += (1 - uu) * left[:, None] + uu * right[:, None] - corners
    xy[0], xy[-1], xy[:, 0], xy[:, -1] = top, bottom, left, right
    return xy


def boundary_variants(mask, anchor):
    """Return both hypotheses and exact anchor fallbacks with explicit reasons."""
    anchor = np.asarray(anchor, dtype=np.float64)
    check_grid(anchor)
    agreement = mask_agreement(anchor, mask)
    diagnostics = {"anchor_mask_agreement": agreement, "metric_aspect_recovered": False}
    fallback = {
        "xy": anchor.copy(),
        "geometry_diagnostics": {**diagnostics, "boundary_used": False},
    }
    try:
        borders = contour_borders(mask, anchor)
        coons = coons_patch(*borders)
        check_grid(coons)
    except ValueError as exc:
        fallback["geometry_diagnostics"]["boundary_fallback"] = str(exc)
        return {
            name: fallback
            for name in ("boundary-coons", "boundary-model", "boundary-gated")
        }

    native = sample_grid(anchor, unit_grid(GRID_HW))
    anchor_coons = coons_patch(native[0], native[-1], native[:, 0], native[:, -1])
    proposal = coons + native - anchor_coons
    proposal[0], proposal[-1] = coons[0], coons[-1]
    proposal[:, 0], proposal[:, -1] = coons[:, 0], coons[:, -1]
    model_failure = None
    try:
        check_grid(proposal)
        model = proposal
    except ValueError as exc:
        model_failure = str(exc)
        model = coons

    results = {}
    for name, xy in (("boundary-coons", coons), ("boundary-model", model)):
        results[name] = {
            "xy": xy,
            "geometry_diagnostics": {
                **diagnostics,
                "boundary_used": True,
                "interior_residual_used": name == "boundary-model"
                and model_failure is None,
                "model_proposal_failure": model_failure,
                "result_mask_agreement": mask_agreement(xy, mask),
            },
        }

    results["boundary-model"]["proposal"] = proposal
    severe_mismatch = (
        agreement["sampled_paper_fraction"] < 0.9
        or agreement["predicted_paper_coverage"] < 0.9
    )
    results["boundary-gated"] = (
        results["boundary-model"] if severe_mismatch else fallback
    )
    return results
