"""Experimental RGB-supported correction of an existing backward grid.

This is deliberately not a page detector. It trusts a narrow geometric prior
and accepts only persistent, locally coherent bright-paper/darker-background
steps. Ambiguous, cropped, dark or low-contrast boundaries leave the map alone.
No RGB pixels are changed and no annotations or physical dimensions are inputs.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
import math

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve

from oneshotscan.geometry.resample import as_float_image, bilinear_samples


@dataclass(frozen=True)
class BoundaryRefinementConfig:
    """One fixed, conservative configuration; distances are source pixels.

    A 1.2%-of-short-edge search covers small placement errors, not a new page
    hypothesis. Persistent 8%-luma steps reject ordinary paper texture; five
    adjacent observations and two supporting sides reject isolated clutter.
    Regularization is expressed on the input grid's four-neighbor graph.
    """

    search_fraction: float = 0.012
    minimum_search_px: float = 4.0
    maximum_search_px: float = 24.0
    sample_step_px: float = 0.5
    minimum_gradient: float = 0.025
    minimum_contrast: float = 0.08
    minimum_paper_luma: float = 0.55
    maximum_band_variation: float = 0.15
    minimum_tangent_agreement: float = 0.8
    competing_peak_ratio: float = 0.75
    minimum_run: int = 5
    minimum_side_fraction: float = 0.30
    maximum_neighbor_difference_px: float = 2.0
    minimum_sides: int = 2
    observation_weight: float = 12.0
    laplacian_weight: float = 1.0
    biharmonic_weight: float = 4.0
    zero_displacement_weight: float = 0.05
    minimum_jacobian_ratio: float = 0.25

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.minimum_search_px > self.maximum_search_px:
            raise ValueError("Minimum search distance exceeds maximum")
        if not isinstance(self.minimum_run, int) or self.minimum_run < 3:
            raise ValueError("A coherent run needs at least three observations")
        if not isinstance(self.minimum_sides, int) or not 1 <= self.minimum_sides <= 4:
            raise ValueError("Required supporting sides must be in [1, 4]")
        for name in (
            "minimum_tangent_agreement", "competing_peak_ratio",
            "minimum_side_fraction", "minimum_jacobian_ratio",
        ):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must not exceed one")


@dataclass(frozen=True)
class BoundaryRefinementResult:
    xy: np.ndarray
    diagnostics: dict
    constraint_indices: np.ndarray
    constraint_targets_xy: np.ndarray


def cell_jacobians(xy):
    """Determinants at all four corners of each bilinear grid cell."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 3 or xy.shape[-1] != 2 or min(xy.shape[:2]) < 3:
        raise ValueError("Expected a finite rows x columns x 2 grid")
    if not np.isfinite(xy).all():
        raise ValueError("Grid coordinates must be finite")
    across_top = xy[:-1, 1:] - xy[:-1, :-1]
    across_bottom = xy[1:, 1:] - xy[1:, :-1]
    down_left = xy[1:, :-1] - xy[:-1, :-1]
    down_right = xy[1:, 1:] - xy[:-1, 1:]

    def cross(first, second):
        return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]

    return np.stack((
        cross(across_top, down_left), cross(across_top, down_right),
        cross(across_bottom, down_left), cross(across_bottom, down_right),
    ))


def _sides(xy):
    rows, columns = xy.shape[:2]
    return (
        ("top", [(0, column) for column in range(columns)], xy[0], xy[1]),
        ("bottom", [(rows - 1, column) for column in range(columns)], xy[-1], xy[-2]),
        ("left", [(row, 0) for row in range(rows)], xy[:, 0], xy[:, 1]),
        ("right", [(row, columns - 1) for row in range(rows)], xy[:, -1], xy[:, -2]),
    )


def _edge_observation(photo, point, tangent, outward, radius, config):
    """Return a subpixel normal offset only for an unambiguous persistent step."""
    band = min(8.0, max(4.0, 0.75 * radius))
    step = config.sample_step_px
    extent = math.ceil((radius + band + 2) / step)
    offsets = np.arange(-extent, extent + 1) * step
    tangent_offsets = np.linspace(-max(4.0, band), max(4.0, band), 5)
    locations = (
        point + offsets[:, None, None] * outward
        + tangent_offsets[None, :, None] * tangent
    )
    pixels, supported = bilinear_samples(photo, locations)
    # Cropped contours have no measured outside support. Do not extrapolate it.
    if not supported.all():
        return None
    luma = pixels @ np.array([0.2126, 0.7152, 0.0722])
    smooth = gaussian_filter1d(luma, sigma=0.8 / step, axis=0, mode="nearest")
    derivatives = -np.gradient(smooth, step, axis=0)
    gradients = np.median(derivatives, axis=1)
    scores = np.zeros(len(offsets))
    for index in np.flatnonzero(np.abs(offsets) <= radius):
        if gradients[index] < config.minimum_gradient:
            continue
        inside = np.stack([
            np.interp(offsets[index] - distance, offsets, smooth[:, column])
            for column in range(5) for distance in (0.5 * band, 0.75 * band, band)
        ]).reshape(5, 3)
        outside = np.stack([
            np.interp(offsets[index] + distance, offsets, smooth[:, column])
            for column in range(5) for distance in (0.5 * band, 0.75 * band, band)
        ]).reshape(5, 3)
        contrast = np.median(inside) - np.median(outside)
        agreement = (
            (np.median(inside, axis=1) - np.median(outside, axis=1)
             >= config.minimum_contrast)
            & (derivatives[index] >= 0.5 * config.minimum_gradient)
        ).mean()
        # Thin text strokes are dark only briefly; stable outside bands rule
        # them out. Inside variation additionally avoids snapping printed art.
        variation = max(
            np.quantile(inside, 0.9) - np.quantile(inside, 0.1),
            np.quantile(outside, 0.9) - np.quantile(outside, 0.1),
        )
        if (
            np.median(inside) >= config.minimum_paper_luma
            and contrast >= config.minimum_contrast
            and agreement >= config.minimum_tangent_agreement
            and variation <= config.maximum_band_variation
        ):
            scores[index] = gradients[index]
    best = int(np.argmax(scores))
    if scores[best] <= 0 or abs(offsets[best]) >= radius - step:
        return None
    separated = np.abs(offsets - offsets[best]) > 3.0
    if np.any(scores[separated] >= config.competing_peak_ratio * scores[best]):
        return None
    # Refine the derivative peak, not the broad plateau of a band contrast.
    peak = offsets[best]
    if 0 < best < len(offsets) - 1:
        left, center, right = gradients[best - 1 : best + 2]
        curvature = left - 2 * center + right
        if curvature < -1e-12:
            peak += step * float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
    return float(peak), float(scores[best])


def _coherent_observations(photo, xy, radius, config):
    indices, targets, side_diagnostics = [], [], {}
    for name, node_indices, points, inside in _sides(xy):
        observations = {}
        # Corners do not have a unique boundary normal. Let the smooth map
        # infer their displacement from nearby independent side observations.
        for number in range(2, len(points) - 2):
            tangent = points[number + 1] - points[number - 1]
            length = np.linalg.norm(tangent)
            if length <= 1e-8:
                continue
            tangent = tangent / length
            outward = np.array([-tangent[1], tangent[0]])
            if outward @ (points[number] - inside[number]) < 0:
                outward = -outward
            evidence = _edge_observation(
                photo, points[number], tangent, outward, radius, config
            )
            if evidence is not None:
                observations[number] = (*evidence, outward)
        runs, current = [], []
        for number in range(2, len(points) - 2):
            coherent = number in observations
            if coherent and current:
                coherent = abs(
                    observations[number][0] - observations[current[-1]][0]
                ) <= config.maximum_neighbor_difference_px
            if not coherent:
                runs.append(current)
                current = []
            if number in observations:
                current.append(number)
        runs.append(current)
        accepted = [number for run in runs if len(run) >= config.minimum_run for number in run]
        needed = max(
            config.minimum_run,
            math.ceil(config.minimum_side_fraction * max(0, len(points) - 4)),
        )
        if len(accepted) < needed:
            accepted = []
        side_diagnostics[name] = {
            "searched_nodes": max(0, len(points) - 4),
            "local_candidates": len(observations),
            "coherent_observations": len(accepted),
        }
        for number in accepted:
            offset, _, outward = observations[number]
            indices.append(node_indices[number])
            targets.append(points[number] + offset * outward)
    return (
        np.asarray(indices, dtype=np.int64).reshape(-1, 2),
        np.asarray(targets, dtype=np.float64).reshape(-1, 2),
        side_diagnostics,
    )


@lru_cache(maxsize=4)
def _grid_laplacian(shape):
    rows, columns = shape
    labels = np.arange(rows * columns).reshape(shape)
    first = np.concatenate((labels[:, :-1].ravel(), labels[:-1].ravel()))
    second = np.concatenate((labels[:, 1:].ravel(), labels[1:].ravel()))
    edge_rows = np.concatenate((first, first, second, second))
    edge_columns = np.concatenate((first, second, first, second))
    values = np.concatenate((np.ones(len(first)), -np.ones(len(first)),
                             -np.ones(len(first)), np.ones(len(first))))
    return sparse.coo_matrix(
        (values, (edge_rows, edge_columns)), shape=(rows * columns,) * 2
    ).tocsr()


def _extend_displacement(xy, indices, targets, config):
    """Minimize observed error + graph membrane/bending + zero-change prior."""
    laplacian = _grid_laplacian(xy.shape[:2])
    count = xy.shape[0] * xy.shape[1]
    flat_indices = np.ravel_multi_index(indices.T, xy.shape[:2])
    weights = np.zeros(count)
    weights[flat_indices] = config.observation_weight
    right = np.zeros((count, 2))
    right[flat_indices] = config.observation_weight * (
        targets - xy[indices[:, 0], indices[:, 1]]
    )
    system = (
        sparse.diags(weights + config.zero_displacement_weight)
        + config.laplacian_weight * laplacian
        + config.biharmonic_weight * (laplacian.T @ laplacian)
    ).tocsc()
    displacement = spsolve(system, right)
    return np.asarray(displacement).reshape(xy.shape)


def refine_boundary_grid(photo, xy, *, config=BoundaryRefinementConfig()):
    """Return corrected source coordinates or an exact conservative fallback.

    The caller may render the result from the unchanged source photograph.
    Jacobians certify local bilinear-cell orientation, not global injectivity,
    document correctness, physical visibility or an absence of occlusions.
    """
    photo = as_float_image(photo, copy=False)
    if photo.ndim != 3 or photo.shape[-1] != 3:
        raise ValueError("Boundary refinement requires ordinary RGB")
    original = np.asarray(xy, dtype=np.float64).copy()
    before = cell_jacobians(original)
    if before.min() <= 1e-8:
        raise ValueError("The input grid is already folded, mirrored or degenerate")
    if np.prod(original.shape[:2]) > 10000:
        raise ValueError("Experimental refinement supports at most 10000 grid nodes")
    radius = float(np.clip(
        config.search_fraction * min(photo.shape[:2]),
        config.minimum_search_px, config.maximum_search_px,
    ))
    indices, targets, sides = _coherent_observations(photo, original, radius, config)
    supporting_sides = sum(item["coherent_observations"] > 0 for item in sides.values())
    diagnostics = {
        "method": "experimental-rgb-boundary-biharmonic-v2",
        "config": asdict(config),
        "input_contract": ["ordinary RGB", "existing positive-Jacobian backward grid"],
        "annotation_inputs": False,
        "rgb_modified": False,
        "search_radius_source_px": radius,
        "side_evidence": sides,
        "supporting_sides": supporting_sides,
        "constraint_count": len(indices),
        "minimum_input_cell_jacobian": float(before.min()),
        "minimum_output_cell_jacobian": float(before.min()),
        "maximum_displacement_source_px": 0.0,
        "status": "unchanged",
    }

    def fallback(reason):
        diagnostics["reason"] = reason
        return BoundaryRefinementResult(original, diagnostics, indices, targets)

    if supporting_sides < config.minimum_sides:
        return fallback("insufficient persistent, coherent multi-side RGB edges")
    try:
        displacement = _extend_displacement(original, indices, targets, config)
    except (RuntimeError, ValueError) as error:
        return fallback("regularized solve failed: " + str(error))
    if not np.isfinite(displacement).all():
        return fallback("regularized solve returned nonfinite displacement")
    maximum = float(np.linalg.norm(displacement, axis=-1).max())
    if maximum < 0.15:
        return fallback("proposed correction is below the 0.15-pixel dead band")
    if maximum > 1.25 * radius:
        return fallback("proposed correction exceeds the local search trust region")
    candidate = original + displacement
    after = cell_jacobians(candidate)
    if after.min() <= 1e-8 or np.min(after / before) < config.minimum_jacobian_ratio:
        return fallback("proposed correction fails the positive-Jacobian trust guard")
    limit = np.array([photo.shape[1] - 1, photo.shape[0] - 1])
    old_inside = ((original >= 0) & (original <= limit)).all(axis=-1)
    new_inside = ((candidate >= 0) & (candidate <= limit)).all(axis=-1)
    if np.any(old_inside & ~new_inside):
        return fallback("proposed correction loses previously supported source nodes")
    diagnostics.update(
        status="refined", reason="coherent RGB edges and regularized map passed guards",
        maximum_displacement_source_px=maximum,
        minimum_output_cell_jacobian=float(after.min()),
        minimum_cell_jacobian_ratio=float(np.min(after / before)),
    )
    return BoundaryRefinementResult(candidate, diagnostics, indices, targets)
