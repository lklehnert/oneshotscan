"""Photo-only geometry controls; analysis RGB never becomes output texture."""

import cv2
import numpy as np

from oneshotscan.geometry.equivariant_grid import align_chart, uv_lattice
from oneshotscan.geometry.framed_grid import FramedGridPredictor
from oneshotscan.geometry.resample import as_float_image, bilinear_samples
from oneshotscan.pipeline.raw_scan import check_grid, sample_grid


ANALYSIS_HW = (712, 488)
CONTEXT = 0.05


def oriented_frame(mask):
    """Fit a padded oriented box, not a page-flattening homography.

    The longer foreground axis is vertical in analysis. Its sign follows
    source coordinates, NOT text reading orientation. The subsequently
    predicted material chart is aligned to another prediction.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or min(mask.shape) < 2:
        raise ValueError("Expected a two-dimensional foreground mask")

    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("Empty foreground mask")

    contour = max(contours, key=cv2.contourArea)
    center, sides, angle = cv2.minAreaRect(contour)
    area = float(np.prod(sides))
    if min(sides) < 0.1 * min(mask.shape) or area < 0.1 * mask.size:
        raise ValueError("Predicted oriented page box is too small")

    rectangularity = cv2.contourArea(contour) / area
    if rectangularity < 0.65:
        raise ValueError("Foreground is insufficiently rectangular for pose analysis")

    radians = np.deg2rad(angle)
    first = np.array([np.cos(radians), np.sin(radians)])
    second = np.array([-first[1], first[0]])
    vertical = first if sides[0] >= sides[1] else second
    if vertical[1] < 0 or (vertical[1] == 0 and vertical[0] < 0):
        vertical = -vertical

    horizontal = np.array([vertical[1], -vertical[0]])
    margin = CONTEXT * max(sides)
    width = min(sides) + 2 * margin
    height = max(sides) + 2 * margin
    analysis_h, analysis_w = ANALYSIS_HW
    linear = np.column_stack(
        [horizontal * width / (analysis_w - 1), vertical * height / (analysis_h - 1)]
    )
    translation = np.asarray(center) - linear @ np.array(
        [(analysis_w - 1) / 2, (analysis_h - 1) / 2]
    )
    analysis_to_source = np.column_stack([linear, translation])

    tilt = abs(float(np.rad2deg(np.arctan2(vertical[0], vertical[1]))))
    diagnostics = {
        "center_xy": list(center),
        "unpadded_side_lengths": list(sides),
        "rectangularity": float(rectangularity),
        "axis_departure_degrees": min(tilt, 90 - tilt),
        "analysis_to_source": analysis_to_source.tolist(),
        "analysis_hw": list(ANALYSIS_HW),
        "context_fraction": CONTEXT,
    }
    return analysis_to_source, diagnostics


def analyze_oriented(photo, analysis_to_source):
    """Create predictor input only, retaining its pixel-center coordinate map."""
    return cv2.warpAffine(
        as_float_image(photo),
        analysis_to_source,
        ANALYSIS_HW[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def extrapolate_grid(grid, uv):
    """Bilinear endpoint evaluation with linear boundary extrapolation.

    This supplies small analysis-only context around an existing page map.
    It does not recover invisible paper or extrapolate output RGB.
    """
    grid = np.asarray(grid, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    check_grid(grid)
    if uv.shape[-1:] != (2,) or not np.isfinite(uv).all():
        raise ValueError("Expected finite material queries")

    locations = uv * [grid.shape[1] - 1, grid.shape[0] - 1]
    lower = np.floor(locations).astype(np.int64)
    lower = np.clip(lower, [0, 0], [grid.shape[1] - 2, grid.shape[0] - 2])
    fraction = locations - lower
    x, y = lower[..., 0], lower[..., 1]
    fx, fy = fraction[..., 0, None], fraction[..., 1, None]
    top = (1 - fx) * grid[y, x] + fx * grid[y, x + 1]
    bottom = (1 - fx) * grid[y + 1, x] + fx * grid[y + 1, x + 1]
    return (1 - fy) * top + fy * bottom


def rectified_analysis(photo, anchor):
    """Analyze the first scan plus5% context, sampled from the original RGB."""
    uv = uv_lattice(ANALYSIS_HW)
    expanded_uv = (1 + 2 * CONTEXT) * uv - CONTEXT
    source_xy = extrapolate_grid(anchor, expanded_uv)
    image, supported = bilinear_samples(as_float_image(photo), source_xy)
    image[~supported] = 0
    return image


def nonlinear_correction(predicted, shape):
    """Remove the second model's global affine pose before composing geometry."""
    uv = uv_lattice(shape)
    design = np.column_stack([uv.reshape(-1, 2), np.ones(uv.shape[0] * uv.shape[1])])
    coefficients = np.linalg.lstsq(design, predicted.reshape(-1, 2), rcond=None)[0]
    affine = (design @ coefficients).reshape(predicted.shape)
    extent = np.asarray(ANALYSIS_HW[::-1], dtype=float) - 1
    correction = (predicted - affine) / extent
    correction *= 1 + 2 * CONTEXT

    # A fixed half-step leaves every existing boundary coordinate unchanged.
    taper = np.sin(np.pi * uv[..., 0]) * np.sin(np.pi * uv[..., 1])
    correction *= 0.5 * taper[..., None]
    correction[[0, -1], :, :] = 0
    correction[:, [0, -1], :] = 0
    return uv, correction


def cell_areas(grid):
    """Signed Jacobian at all four corners of each bilinear cell."""
    top = grid[:-1, 1:] - grid[:-1, :-1]
    bottom = grid[1:, 1:] - grid[1:, :-1]
    left = grid[1:, :-1] - grid[:-1, :-1]
    right = grid[1:, 1:] - grid[:-1, 1:]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    return np.stack(
        [cross(top, left), cross(top, right), cross(bottom, left), cross(bottom, right)]
    )


def correction_guard(anchor, proposal, query, source_hw):
    """Trust, local orientation and support guards, not an accuracy test."""
    if not np.isfinite(query).all():
        return "nonfinite material query"

    if np.max(np.linalg.norm(query - uv_lattice(anchor.shape[:2]), axis=-1)) > 0.025:
        return "material displacement exceeds2.5%"

    if (query < 0).any() or (query > 1).any():
        return "composition leaves existing material domain"

    try:
        check_grid(proposal)
        if np.min(cell_areas(proposal) / cell_areas(anchor)) < 0.25:
            return "cell area falls below25% of anchor"
    except ValueError as exc:
        return str(exc)

    bounds = np.asarray(source_hw[::-1]) - 1

    def supported(grid):
        return ((grid >= 0) & (grid <= bounds)).all(axis=-1)

    if np.mean(supported(anchor) & ~supported(proposal)) > 0.005:
        return "node photo-support loss exceeds0.5%"

    return None


class GeometryControls:
    """Compute all fixed controls from RGB, never a target or a capture ID."""

    def __init__(self, predictor, foreground):
        self.predictor = predictor
        self.foreground = foreground
        self.framed = FramedGridPredictor(
            predictor,
            foreground=foreground,
            multiple_views=True,
            safe_fallback=True,
        )
        self.analysis_predictor = FramedGridPredictor(
            predictor, multiple_views=True, safe_fallback=True
        )

    def oriented(self, photo, anchor):
        mask = self.foreground.predict(photo) > 0
        transform, diagnostics = oriented_frame(mask)
        analysis = analyze_oriented(photo, transform)
        prediction = self.analysis_predictor.predict_frame(analysis)["xy"]
        source_xy = prediction @ transform[:, :2].T + transform[:, 2]
        source_xy, turns, distance = align_chart(source_xy, anchor)
        check_grid(source_xy)
        diagnostics.update(
            chart_turns_against_predicted_anchor=turns,
            median_anchor_disagreement_px=distance,
            used=True,
        )
        return {"xy": source_xy, "geometry_diagnostics": diagnostics}

    def iterate(self, photo, anchor):
        analysis = rectified_analysis(photo, anchor)
        prediction = self.analysis_predictor.predict_frame(analysis)["xy"]
        identity = (uv_lattice(anchor.shape[:2]) + CONTEXT) / (1 + 2 * CONTEXT)
        identity *= np.asarray(ANALYSIS_HW[::-1], dtype=float) - 1
        prediction, turns, _ = align_chart(prediction, identity)

        uv, correction = nonlinear_correction(prediction, anchor.shape[:2])
        query = uv + correction
        proposal = sample_grid(anchor, query)
        proposal[[0, -1], :, :] = anchor[[0, -1], :, :]
        proposal[:, [0, -1], :] = anchor[:, [0, -1], :]
        rejection = correction_guard(anchor, proposal, query, photo.shape[:2])
        diagnostics = {
            "used": rejection is None,
            "proposal_rejection": rejection,
            "maximum_material_displacement": float(
                np.linalg.norm(correction, axis=-1).max()
            ),
            "maximum_source_displacement_px": float(
                np.linalg.norm(proposal - anchor, axis=-1).max()
            ),
            "analysis_chart_turns": turns,
            "boundaries_preserved": True,
            "affine_component_removed": True,
        }
        return {
            "xy": proposal if rejection is None else anchor.copy(),
            "geometry_diagnostics": diagnostics,
            "proposal": proposal,
        }

    def predict_variants(self, photo):
        base = self.framed.predict_frame(photo)
        anchor = base["xy"]
        check_grid(anchor)

        try:
            oriented = self.oriented(photo, anchor)
        except ValueError as exc:
            oriented = {
                "xy": anchor.copy(),
                "geometry_diagnostics": {"used": False, "fallback": str(exc)},
            }

        diagnostic = oriented["geometry_diagnostics"]
        if diagnostic.get("used") and diagnostic["axis_departure_degrees"] >= 10:
            gated = oriented
        else:
            gated = {
                "xy": anchor.copy(),
                "geometry_diagnostics": {
                    "used": False,
                    "fallback": "pose gate: retain framed anchor",
                    "oriented_diagnostics": diagnostic,
                },
            }

        try:
            iterative = self.iterate(photo, anchor)
        except ValueError as exc:
            iterative = {
                "xy": anchor.copy(),
                "geometry_diagnostics": {"used": False, "fallback": str(exc)},
            }

        return {
            "oriented-balanced": oriented,
            "rotation-gated": gated,
            "iterative-framed": iterative,
        }
