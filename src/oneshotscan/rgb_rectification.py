"""Classical full-page resampling from learned RGB boundary and grid outputs."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.geometry import BackwardMap, dense_backward_map
from oneshotscan.grid import GridSpec
from oneshotscan.pipeline import Restoration
from oneshotscan.resample import as_float_image, resample


@dataclass(frozen=True)
class PageSide:
    parameter: np.ndarray
    distance: np.ndarray
    arc_distance: np.ndarray
    xy: np.ndarray

    def sample(self, parameter):
        distance = np.interp(parameter, self.parameter, self.distance)
        return np.stack(
            [
                np.interp(distance, self.arc_distance, self.xy[:, axis])
                for axis in (0, 1)
            ],
            axis=-1,
        )


def _page_side(arc, predicted):
    arc_distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=-1))]

    if len(arc) < 2 or arc_distance[-1] < 2:
        raise ValueError("The predicted RGB page side is degenerate")

    distance = arc_distance[cKDTree(arc).query(predicted)[1]]
    distance[0], distance[-1] = 0.0, arc_distance[-1]
    keep = [0]

    for index in range(1, len(distance) - 1):
        if distance[keep[-1]] + 0.1 < distance[index] < distance[-1]:
            keep.append(index)

    keep.append(len(distance) - 1)

    if len(keep) < 0.6 * len(distance):
        raise ValueError(
            "Learned grid and RGB boundary do not have monotone correspondence"
        )

    return PageSide(
        np.asarray(keep) / (len(distance) - 1),
        distance[keep],
        arc_distance,
        arc,
    )


def boundary_sides(mask, grid):
    """Associate a learned mask contour with the learned grid's four sides."""
    mask = np.asarray(mask)
    grid = np.asarray(grid, dtype=float)

    if (
        mask.ndim != 2
        or mask.dtype != np.bool_
        or not mask.any()
        or grid.ndim != 3
        or grid.shape[-1] != 2
        or min(grid.shape[:2]) < 3
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Boundary association needs a boolean mask and finite xy grid")

    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("A complete page requires visible margins in the input photo")

    # Cover boundary pixels while excluding background from interpolation taps.
    guarded = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(guarded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0].astype(float)
    vertices = cv2.approxPolyDP(contour.astype(np.float32), 1.5, True)[:, 0]
    predicted = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    corners = vertices[cKDTree(vertices).query(predicted)[1]]
    indices = cKDTree(contour).query(corners)[1]

    if len(np.unique(indices)) != 4:
        raise ValueError("The learned grid cannot distinguish four page corners")

    ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        contour = contour[::-1]
        indices = len(contour) - 1 - indices
        ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        raise ValueError("RGB boundary and point grid have inconsistent orientation")

    contour = np.roll(contour, -int(indices[0]), axis=0)
    contour = np.vstack((contour, contour[:1]))
    stops = [*ordered.tolist(), len(contour) - 1]
    arcs = [contour[first : last + 1] for first, last in zip(stops[:-1], stops[1:])]
    sides = (
        _page_side(arcs[0], grid[0]),
        _page_side(arcs[1], grid[:, -1]),
        _page_side(arcs[2][::-1], grid[-1]),
        _page_side(arcs[3][::-1], grid[:, 0]),
    )
    return sides


def automatic_output_shape(aspect_ratio, grid, *, maximum_edge=1200):
    """Choose pixel dimensions from predicted proportions and observed sampling."""
    grid = np.asarray(grid)

    if not np.isfinite(aspect_ratio) or not 0.2 <= aspect_ratio <= 5:
        raise ValueError("Predicted page aspect ratio is outside [0.2, 5]")

    if grid.ndim != 3 or grid.shape[-1] != 2 or not np.isfinite(grid).all():
        raise ValueError("Output sizing requires a finite page grid")

    width = np.median(np.linalg.norm(np.diff(grid, axis=1), axis=-1).sum(axis=1))
    height = np.median(np.linalg.norm(np.diff(grid, axis=0), axis=-1).sum(axis=0))
    long_edge = int(np.clip(max(width, height), 64, maximum_edge))

    if aspect_ratio >= 1:
        return max(2, round((long_edge - 1) / aspect_ratio) + 1), long_edge

    return long_edge, max(2, round((long_edge - 1) * aspect_ratio) + 1)


def rgb_backward_map(boundary, grid, output_hw):
    """Interpolate model outputs; boundary corrections contain no trained weights."""
    grid = np.asarray(grid, dtype=float)
    mask = np.asarray(boundary["mask"], dtype=bool)
    sides = boundary_sides(mask, grid)
    spec = GridSpec(*grid.shape[:2])
    original = dense_backward_map(spec, grid.reshape(-1, 2), output_hw)
    xy = original.xy.astype(float)
    v, u = np.meshgrid(
        np.linspace(0, 1, output_hw[0]),
        np.linspace(0, 1, output_hw[1]),
        indexing="ij",
    )

    def grid_edge(edge, parameter):
        return np.stack(
            [
                np.interp(parameter, np.linspace(0, 1, len(edge)), edge[:, axis])
                for axis in (0, 1)
            ],
            axis=-1,
        )

    edges = (grid[0], grid[:, -1], grid[-1], grid[:, 0])
    positions = (u, v, u, v)
    distances = (v, 1 - u, 1 - v, u)
    weights = [np.clip(1 - distance / 0.2, 0, 1) for distance in distances]

    for side, edge, position, weight in zip(
        sides, edges, positions, weights, strict=True
    ):
        delta = side.sample(position) - grid_edge(edge, position)
        xy += weight[..., None] * delta

    # Inclusion/exclusion preserves both boundary curves in each corner.
    for first, second, delta in (
        (0, 3, sides[0].sample(0) - grid[0, 0]),
        (0, 1, sides[0].sample(1) - grid[0, -1]),
        (2, 1, sides[2].sample(1) - grid[-1, -1]),
        (2, 3, sides[2].sample(0) - grid[-1, 0]),
    ):
        xy -= (weights[first] * weights[second])[..., None] * delta

    dy, dx = np.gradient(xy, axis=(0, 1))
    determinant = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    orientation = np.sign(np.median(determinant))
    valid = original.valid & (determinant * orientation > 1e-8)
    boundary_valid = np.r_[valid[0], valid[-1], valid[:, 0], valid[:, -1]]

    if valid.mean() < 0.98 or not boundary_valid.all():
        raise ValueError("The RGB point grid folds or overlaps at the page boundary")

    loop = np.concatenate((xy[0], xy[1:, -1], xy[-1, -2::-1], xy[-2:0:-1, 0]))
    footprint = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillPoly(footprint, [np.rint(loop).astype(np.int32)], 1)
    coverage = float((mask & footprint.astype(bool)).sum() / mask.sum())

    if coverage < 0.995:
        raise ValueError(
            "The output would omit part of the predicted full-page boundary"
        )

    return BackwardMap(
        xy.astype(np.float32),
        valid,
        valid.astype(np.float32),
        {
            **original.diagnostics,
            "method": "RGB grid interpolation with boundary-curve correction",
            "extent": "complete predicted page",
            "boundary_source": "learned from the same ordinary RGB photo",
            "grid_source": "learned material-coordinate grid from ordinary RGB",
            "predicted_mask_footprint_coverage": coverage,
            "independently_measured_geometry": False,
            "marker_channel_used": False,
            "nominal_grid_shape": [spec.rows, spec.cols],
        },
        mask,
    )


def rectify_rgb(photo, boundary, grid_prediction, aspect_ratio):
    photo = as_float_image(photo)
    grid = grid_prediction["xy"]
    output_hw = automatic_output_shape(aspect_ratio, grid)
    backward = rgb_backward_map(boundary, grid, output_hw)
    sampled = resample(photo, backward, filter_name="bilinear")
    return Restoration(
        sampled,
        backward,
        np.asarray(grid).reshape(-1, 2),
        {
            **backward.diagnostics,
            "width_over_height": float(aspect_ratio),
            "output_hw": list(output_hw),
            "resampling": sampled.diagnostics,
            "source_pixel_policy": "masked geometric resampling of the input RGB photo",
            "content_generation": False,
        },
    )
