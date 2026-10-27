"""Classical full-page resampling from learned RGB boundary and grid outputs."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.geometry.interpolation import BackwardMap, BilinearGridMap
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.pipeline.restoration import Restoration
from oneshotscan.geometry.resample import as_float_image, resample_bilinear_tiled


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


def _segment_distances(arc, predicted, arc_distance):
    segments = np.diff(arc, axis=0)
    squared_length = np.square(segments).sum(axis=-1)
    distance = np.empty(len(predicted))

    # Bound the temporary point-by-segment arrays for high-resolution contours.
    for start in range(0, len(predicted), 16):
        points = predicted[start : start + 16]
        offset = points[:, None, :] - arc[None, :-1, :]
        fraction = np.clip(
            (offset * segments[None]).sum(axis=-1) / np.maximum(squared_length, 1e-12),
            0,
            1,
        )
        projected = arc[None, :-1] + fraction[..., None] * segments[None]
        squared_distance = np.square(projected - points[:, None]).sum(axis=-1)
        nearest = squared_distance.argmin(axis=1)
        distance[start : start + len(points)] = arc_distance[nearest] + fraction[
            np.arange(len(points)), nearest
        ] * np.sqrt(squared_length[nearest])

    return distance


def _page_side(arc, predicted, *, continuous=False, correspondence="projected"):
    arc_distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=-1))]

    if len(arc) < 2 or arc_distance[-1] < 2:
        raise ValueError("The predicted RGB page side is degenerate")

    if correspondence == "template_speed":
        progress = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(predicted, axis=0), axis=-1))
        ]

        if not np.isfinite(progress).all() or not (np.diff(progress) > 0).all():
            raise ValueError("The learned page side needs strictly positive progress")

        distance = progress / progress[-1] * arc_distance[-1]
        return PageSide(np.linspace(0, 1, len(predicted)), distance, arc_distance, arc)
    elif correspondence == "projected":
        distance = (
            _segment_distances(arc, predicted, arc_distance)
            if continuous
            else arc_distance[cKDTree(arc).query(predicted)[1]]
        )
    else:
        raise ValueError("Unknown boundary correspondence")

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


def boundary_sides(
    mask,
    grid,
    *,
    continuous=False,
    simplification=0.0,
    correspondence="projected",
    corner_fraction=0.0,
):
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
    corner_epsilon = max(
        1.5, corner_fraction * cv2.arcLength(contour.astype(np.float32), True)
    )
    vertices = cv2.approxPolyDP(contour.astype(np.float32), corner_epsilon, True)[:, 0]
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

    if simplification:
        arcs = [
            cv2.approxPolyDP(arc.astype(np.float32), simplification, False)[
                :, 0
            ].astype(float)
            for arc in arcs
        ]

    arcs = (arcs[0], arcs[1], arcs[2][::-1], arcs[3][::-1])
    edges = (grid[0], grid[:, -1], grid[-1], grid[:, 0])
    return tuple(
        _page_side(arc, edge, continuous=continuous, correspondence=correspondence)
        for arc, edge in zip(arcs, edges, strict=True)
    )


def automatic_output_shape(aspect_ratio, grid, *, maximum_edge=None):
    """Choose pixel dimensions from predicted proportions and observed sampling."""
    grid = np.asarray(grid)

    if not np.isfinite(aspect_ratio) or not 0.2 <= aspect_ratio <= 5:
        raise ValueError("Predicted page aspect ratio is outside [0.2, 5]")

    if (
        grid.ndim != 3
        or grid.shape[-1] != 2
        or min(grid.shape[:2]) < 2
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Output sizing requires a finite page grid")

    width = np.median(np.linalg.norm(np.diff(grid, axis=1), axis=-1).sum(axis=1))
    height = np.median(np.linalg.norm(np.diff(grid, axis=0), axis=-1).sum(axis=0))
    if maximum_edge is not None and (
        not isinstance(maximum_edge, int)
        or isinstance(maximum_edge, bool)
        or maximum_edge < 64
    ):
        raise ValueError("Maximum edge must be an integer of at least 64 pixels")

    observed_edge = max(width, height)
    limited_edge = (
        observed_edge if maximum_edge is None else min(observed_edge, maximum_edge)
    )
    long_edge = max(64, int(limited_edge))

    if aspect_ratio >= 1:
        return max(2, round((long_edge - 1) / aspect_ratio) + 1), long_edge

    return long_edge, max(2, round((long_edge - 1) * aspect_ratio) + 1)


def _corrected_tile(interpolator, sides, v, u):
    original = interpolator.sample(v, u)
    xy = original.xy.astype(float)
    grid = interpolator.grid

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
    valid = original.valid & (determinant * interpolator.orientation > 1e-8)
    return xy.astype(np.float32), valid


def _boundary_is_valid(interpolator, sides, material_v, material_u):
    """Check the perimeter using the same finite differences as rendered tiles."""
    for rows, columns, edge in (
        (material_v[:2], material_u, (0, slice(None))),
        (material_v[-2:], material_u, (-1, slice(None))),
        (material_v, material_u[:2], (slice(None), 0)),
        (material_v, material_u[-2:], (slice(None), -1)),
    ):
        v, u = np.broadcast_arrays(rows[:, None], columns[None, :])
        _, valid = _corrected_tile(interpolator, sides, v, u)

        if not valid[edge].all():
            return False

    return True


def _render_rgb_map(
    mask,
    grid,
    output_hw,
    tile_rows,
    *,
    continuous,
    simplification,
    correspondence="projected",
    corner_fraction=0.0,
):
    sides = boundary_sides(
        mask,
        grid,
        continuous=continuous,
        simplification=simplification,
        correspondence=correspondence,
        corner_fraction=corner_fraction,
    )
    spec = GridSpec(*grid.shape[:2])
    interpolator = BilinearGridMap.prepare(spec, grid.reshape(-1, 2))
    material_u = np.linspace(0, 1, output_hw[1])
    material_v = np.linspace(0, 1, output_hw[0])

    # Retry candidates must pass the exact perimeter check before allocating a map.
    if continuous and not _boundary_is_valid(
        interpolator, sides, material_v, material_u
    ):
        raise ValueError("The RGB point grid folds or overlaps at the page boundary")

    xy = np.empty((*output_hw, 2), dtype=np.float32)
    valid = np.empty(output_hw, dtype=bool)

    for start in range(0, output_hw[0], tile_rows):
        stop = min(start + tile_rows, output_hw[0])
        first = max(0, start - 1)
        last = min(output_hw[0], stop + 1)
        v, u = np.broadcast_arrays(material_v[first:last, None], material_u[None, :])
        tile_xy, tile_valid = _corrected_tile(interpolator, sides, v, u)
        core = slice(start - first, stop - first)
        xy[start:stop] = tile_xy[core]
        valid[start:stop] = tile_valid[core]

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
        xy,
        valid,
        valid.astype(np.float32),
        {
            **interpolator.diagnostics,
            "method": "RGB grid interpolation with boundary-curve correction",
            "extent": "complete predicted page",
            "map_evaluation": "global material coordinates in row tiles",
            "tile_rows": tile_rows,
            "maximum_map_tile_pixels": min(output_hw[0], tile_rows + 2) * output_hw[1],
            "dense_map_storage_bytes": int(xy.nbytes + valid.nbytes * 5),
            "boundary_source": "learned from the same ordinary RGB photo",
            "boundary_curve_association": (
                "continuous polyline" if continuous else "nearest contour vertex"
            ),
            "boundary_simplification_source_px": simplification,
            "boundary_curve_correspondence": correspondence,
            "boundary_corner_perimeter_fraction": corner_fraction,
            "grid_source": "learned material-coordinate grid from ordinary RGB",
            "predicted_mask_footprint_coverage": coverage,
            "independently_measured_geometry": False,
            "marker_channel_used": False,
            "nominal_grid_shape": [spec.rows, spec.cols],
        },
        mask,
    )


def rgb_backward_map(boundary, grid, output_hw, *, tile_rows=128):
    """Evaluate the complete material domain in strips with derivative halos."""
    if (
        len(output_hw) != 2
        or any(
            not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_))
            or value < 2
            for value in output_hw
        )
        or not isinstance(tile_rows, int)
        or isinstance(tile_rows, bool)
        or tile_rows < 1
    ):
        raise ValueError("Output dimensions and tile rows must be positive integers")

    grid = np.asarray(grid, dtype=float)
    mask = np.asarray(boundary["mask"], dtype=bool)
    failures = []

    # Preserve accepted legacy maps. Use monotone learned-edge progress only
    # when nearest-point association fails on a stair-stepped boundary curve.
    # Every candidate retains the topology and complete-page coverage checks.
    candidates = (
        (False, 0.0, "projected", 0.0),
        (True, 0.75, "projected", 0.0),
        (True, 1.0, "projected", 0.0),
        (True, 0.75, "template_speed", 0.0),
        (True, 1.0, "template_speed", 0.0),
        (True, 0.75, "template_speed", 0.0025),
        (True, 1.0, "template_speed", 0.0025),
    )

    for continuous, simplification, correspondence, corner_fraction in candidates:
        try:
            backward = _render_rgb_map(
                mask,
                grid,
                output_hw,
                tile_rows,
                continuous=continuous,
                simplification=simplification,
                correspondence=correspondence,
                corner_fraction=corner_fraction,
            )
        except ValueError as error:
            failures.append(error)
            continue

        backward.diagnostics["boundary_curve_attempts"] = len(failures) + 1
        backward.diagnostics["boundary_curve_failed_attempts"] = [
            str(error) for error in failures
        ]
        return backward

    raise failures[0]


def rectify_rgb(photo, boundary, grid_prediction, aspect_ratio):
    photo = as_float_image(photo, copy=False)
    grid = grid_prediction["xy"]
    output_hw = automatic_output_shape(aspect_ratio, grid)
    backward = rgb_backward_map(boundary, grid, output_hw)
    sampled = resample_bilinear_tiled(photo, backward)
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
