"""Observed paper boundaries and a complete material-coordinate backward map."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from oneshotscan.geometry.interpolation import (
    BackwardMap,
    _cell_validity,
    _reject_overlapping_cells,
    bending_matrix,
    dense_backward_map,
)
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.marker_graph import MarkerGraphResult, uv_paper_mask


@dataclass(frozen=True)
class BoundaryCurve:
    nominal: np.ndarray
    distance: np.ndarray
    arc_distance: np.ndarray
    points: np.ndarray

    def __call__(self, position: np.ndarray) -> np.ndarray:
        distance = np.interp(position, self.nominal, self.distance)
        return np.stack(
            [
                np.interp(distance, self.arc_distance, self.points[:, axis])
                for axis in range(2)
            ],
            axis=-1,
        )


def extend_locked_interior(
    graph: MarkerGraphResult,
    region: tuple[slice, slice],
    interior_xy: np.ndarray,
    *,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the collar without changing any previously fitted interior node."""
    shape = graph.dense_xy.shape[:2]
    spec = GridSpec(*shape)
    xy = np.asarray(graph.dense_xy, dtype=float).reshape(-1, 2)
    confidence = np.where(
        graph.dense_reference_verified, graph.dense_confidence, 0.0
    ).astype(float)
    confidence[~np.isfinite(graph.dense_xy).all(axis=-1)] = 0
    confidence[confidence < 0.05] = 0
    # The contour-adjusted perimeter is not a set of printed dot centers.
    confidence[[0, -1], :] = 0
    confidence[:, [0, -1]] = 0
    observed = confidence > 0

    side_bands = (
        observed[1 : region[0].start + 1, 1:-1],
        observed[region[0].stop - 1 : -1, 1:-1],
        observed[1:-1, 1 : region[1].start + 1],
        observed[1:-1, region[1].stop - 1 : -1],
    )

    if any(band.size == 0 or band.mean() < 0.5 for band in side_bands):
        raise ValueError(
            "Full-page mapping needs referenced markers near all four sides"
        )

    fixed = np.zeros(shape, dtype=bool)
    fixed[region] = True
    fixed = fixed.ravel()
    unknown = ~fixed
    values = np.zeros_like(xy)
    values[fixed] = interior_xy.reshape(-1, 2)
    clean = np.where(observed.reshape(-1, 1), xy, 0.0)
    base_weights = confidence.ravel()
    weights = base_weights.copy()
    bending = bending_matrix(spec)
    prior = max(smoothing, 0.02) * (bending.T @ bending)

    for _ in range(3):
        normal = sparse.diags(weights, format="csc") + prior
        rhs = weights[:, None] * clean
        reduced_rhs = rhs[unknown] - normal[unknown][:, fixed] @ values[fixed]
        values[unknown] = spsolve(normal[unknown][:, unknown].tocsc(), reduced_rhs)

        if not np.isfinite(values).all():
            raise ValueError("Full-page collar fitting is underconstrained")

        residual = np.linalg.norm(values - clean, axis=-1)
        weights = base_weights * np.minimum(1, 3 / np.maximum(residual, 1e-12))

    return values.reshape(*shape, 2), confidence


def _curve(arc: np.ndarray, predicted: np.ndarray) -> BoundaryCurve:
    arc_distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=-1))]

    if arc_distance[-1] < 2:
        raise ValueError("Observed paper side is degenerate")

    nearest = cKDTree(arc).query(predicted)[1]
    distance = arc_distance[nearest]
    distance[0], distance[-1] = 0, arc_distance[-1]
    # Preserve the order along the observed boundary; endpoints span its whole arc.
    keep = [0]

    for index in range(1, len(distance) - 1):
        if (
            distance[index] > distance[keep[-1]] + 0.1
            and distance[index] < distance[-1]
        ):
            keep.append(index)

    keep.append(len(distance) - 1)

    if len(keep) < len(distance) * 0.75:
        raise ValueError("Paper-side correspondence is not sufficiently monotone")

    return BoundaryCurve(
        np.asarray(keep, dtype=float), distance[keep], arc_distance, arc
    )


def observed_boundary_curves(
    marker_image: np.ndarray, grid: np.ndarray
) -> tuple[tuple[BoundaryCurve, ...], np.ndarray, dict]:
    """Use marker-channel pixels only; camera-truncated pages fail explicitly."""
    mask = uv_paper_mask(marker_image)

    if not mask.any():
        raise ValueError("The complete paper boundary is not visible in marker pixels")

    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError(
            "Paper touches the camera frame; a full-page scan is unavailable"
        )

    # Preserve the complete pixel footprint and the established collar geometry.
    # The source-support mask, not this uncertainty guard, controls filter taps.
    guarded = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(guarded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0].astype(float)
    predicted_corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    # Nearest raw contour pixels can lie one step along a straight side. That
    # assigns both side tangents to the same direction and collapses the corner.
    # Simplified vertices locate turns; the complete raw arcs are still retained.
    vertices = cv2.approxPolyDP(contour.astype(np.float32), 1.5, True)[:, 0]
    corner_vertices = vertices[cKDTree(vertices).query(predicted_corners)[1]]
    indices = cKDTree(contour).query(corner_vertices)[1]

    if len(np.unique(indices)) != 4:
        raise ValueError("Paper corners cannot be separated on the observed boundary")

    ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        contour = contour[::-1]
        indices = len(contour) - 1 - indices
        ordered = (indices - indices[0]) % len(contour)

    if not np.all(np.diff(ordered) > 0):
        raise ValueError(
            "Paper boundary and referenced lattice have inconsistent order"
        )

    contour = np.roll(contour, -int(indices[0]), axis=0)
    contour = np.vstack((contour, contour[:1]))
    stops = [*ordered.tolist(), len(contour) - 1]
    arcs = [contour[start : stop + 1] for start, stop in zip(stops[:-1], stops[1:])]
    top, right, bottom, left = arcs[0], arcs[1], arcs[2][::-1], arcs[3][::-1]
    curves = (
        _curve(top, grid[0]),
        _curve(right, grid[:, -1]),
        _curve(bottom, grid[-1]),
        _curve(left, grid[:, 0]),
    )
    diagnostics = {
        "boundary_source": "observed UV-channel paper silhouette",
        "boundary_guard_native_px": 1,
        "camera_truncated": False,
        "boundary_contour_pixels": len(contour) - 1,
        "boundary_corners_native_xy": contour[np.asarray(stops[:-1])].tolist(),
    }
    return curves, mask, diagnostics


def _protect_interior_cells(grid: np.ndarray, region: tuple[slice, slice]) -> None:
    """A newly fitted collar must not invalidate previously usable core cells."""
    interior = grid[region]
    core_valid, _ = _cell_validity(interior)
    core_valid, _ = _reject_overlapping_cells(interior, core_valid)
    full_valid, _ = _cell_validity(grid)
    full_valid, _ = _reject_overlapping_cells(grid, full_valid)
    row, column = region
    extended_core = full_valid[row.start : row.stop - 1, column.start : column.stop - 1]

    if np.any(core_valid & ~extended_core):
        raise ValueError(
            "Full-page collar overlaps the fitted interior; complete restoration is unsafe"
        )


def full_page_backward_map(
    marker_image: np.ndarray,
    graph: MarkerGraphResult,
    region: tuple[slice, slice],
    fitted_interior_xy: np.ndarray,
    output_hw: tuple[int, int],
    *,
    smoothing: float = 0.02,
) -> tuple[BackwardMap, np.ndarray]:
    grid, confidence = extend_locked_interior(
        graph, region, fitted_interior_xy, smoothing=smoothing
    )
    curves, paper_mask, diagnostics = observed_boundary_curves(marker_image, grid)
    rows, columns = grid.shape[:2]
    top, right, bottom, left = curves
    grid[0] = top(np.arange(columns))
    grid[-1] = bottom(np.arange(columns))
    grid[:, 0] = left(np.arange(rows))
    grid[:, -1] = right(np.arange(rows))
    _protect_interior_cells(grid, region)
    spec = GridSpec(rows, columns)
    backward = dense_backward_map(
        spec, grid.reshape(-1, 2), output_hw, confidence=confidence.ravel()
    )
    xy = backward.xy.astype(float)
    r, c = np.meshgrid(
        np.linspace(0, rows - 1, output_hw[0]),
        np.linspace(0, columns - 1, output_hw[1]),
        indexing="ij",
    )

    # Correct curved boundaries between lattice vertices. Corrections vanish at
    # the inner edge of the outermost cell, leaving the interior map unchanged.
    for selected, position, fraction, curve, edge in (
        (r < 1, c, 1 - r, top, grid[0]),
        (r > rows - 2, c, r - (rows - 2), bottom, grid[-1]),
        (c < 1, r, 1 - c, left, grid[:, 0]),
        (c > columns - 2, r, c - (columns - 2), right, grid[:, -1]),
    ):
        coordinate = position[selected]
        straight = np.stack(
            [
                np.interp(coordinate, np.arange(len(edge)), edge[:, axis])
                for axis in range(2)
            ],
            axis=-1,
        )
        xy[selected] += fraction[selected, None] * (curve(coordinate) - straight)

    derivative_r, derivative_c = np.gradient(xy, axis=(0, 1))
    determinant = (
        derivative_c[..., 0] * derivative_r[..., 1]
        - derivative_c[..., 1] * derivative_r[..., 0]
    )
    orientation = np.sign(np.median(determinant))
    curved_strip = (r < 1) | (r > rows - 2) | (c < 1) | (c > columns - 2)
    # The regular-grid interior already has exact cell tests. The additional
    # derivative check applies only where curved-edge corrections changed it.
    valid = backward.valid & (~curved_strip | (determinant * orientation > 1e-8))
    boundary_valid = np.r_[valid[0], valid[-1], valid[:, 0], valid[:, -1]]

    if not boundary_valid.all():
        raise ValueError(
            "Observed page boundary produces folded or overlapping edge cells"
        )

    loop = np.concatenate((xy[0], xy[1:, -1], xy[-1, -2::-1], xy[-2:0:-1, 0]))
    footprint = np.zeros(paper_mask.shape, dtype=np.uint8)
    cv2.fillPoly(footprint, [np.rint(loop).astype(np.int32)], 1)
    missing = paper_mask & ~footprint.astype(bool)
    paper_distance = cv2.distanceTransform(paper_mask.astype(np.uint8), cv2.DIST_L2, 5)
    coverage = float(1 - missing.sum() / paper_mask.sum())
    maximum_missing_depth = (
        float(paper_distance[missing].max()) if missing.any() else 0.0
    )

    if coverage < 0.999 or maximum_missing_depth > 1.5:
        raise ValueError(
            "Output sampling does not cover the complete observed paper boundary"
        )

    diagnostics.update(
        backward.diagnostics,
        extent="page",
        nominal_bounds_rc=[[0, rows - 1], [0, columns - 1]],
        observed_paper_footprint_coverage=coverage,
        maximum_missing_paper_depth_native_px=maximum_missing_depth,
        interior_nodes_locked=True,
        boundary_observation_support="silhouette only; no invented dot confidence",
        source_filter_support="observed paper pixels only; normalized masked filtering",
    )
    return (
        BackwardMap(
            xy.astype(np.float32), valid, backward.support, diagnostics, paper_mask
        ),
        grid.reshape(-1, 2),
    )
