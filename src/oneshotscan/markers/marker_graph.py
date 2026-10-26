"""UV centroid refinement and integer grid tracing from learned local directions."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.markers.coded_reference import (
    CodedAnchor,
    coded_reference_origin,
    match_reference_probes,
)
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class MarkerGraphResult:
    xy: np.ndarray
    confidence: np.ndarray
    dense_xy: np.ndarray
    dense_confidence: np.ndarray
    dense_reference_verified: np.ndarray
    diagnostics: dict


def merge_close_centroids(
    points: np.ndarray, strengths: np.ndarray, radius_px: float
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    strengths = np.asarray(strengths, dtype=float)

    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or strengths.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(strengths).all()
        or np.any(strengths <= 0)
        or not np.isfinite(radius_px)
        or radius_px <= 0
    ):
        raise ValueError("Centroid merging needs finite points and positive weights")

    if not len(points):
        return points.copy(), strengths.copy()

    tree = cKDTree(points)
    active = np.ones(len(points), dtype=bool)
    merged = []
    merged_strengths = []

    for index in np.argsort(-strengths, kind="stable"):
        if not active[index]:
            continue

        nearby = np.asarray(tree.query_ball_point(points[index], radius_px), dtype=int)
        nearby = nearby[active[nearby]]
        weight = strengths[nearby]
        merged.append(np.average(points[nearby], axis=0, weights=weight))
        merged_strengths.append(float(weight.max()))
        active[nearby] = False

    return np.asarray(merged), np.asarray(merged_strengths)


def _contrast_component_centroids(
    contrast: np.ndarray, paper: np.ndarray, threshold: float, pitch_px: float
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a connected fluorescent response, including flat-topped anchors."""
    selected = paper & (contrast >= threshold / 2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        selected.astype(np.uint8)
    )

    if count <= 1:
        return np.empty((0, 2)), np.empty(0)

    y, x = np.nonzero(labels)
    label = labels[y, x]
    weight = np.maximum(contrast[y, x] - threshold / 2, 0.0)
    mass = np.bincount(label, weights=weight, minlength=count)
    sum_x = np.bincount(label, weights=weight * x, minlength=count)
    sum_y = np.bincount(label, weights=weight * y, minlength=count)
    strengths = np.zeros(count, dtype=float)
    np.maximum.at(strengths, label, contrast[y, x])
    keep = (mass > 1e-8) & (strengths >= threshold)
    keep[0] = False
    # Connected glare or merged neighboring marks are not single-dot evidence.
    keep &= stats[:, cv2.CC_STAT_WIDTH] <= 1.5 * pitch_px
    keep &= stats[:, cv2.CC_STAT_HEIGHT] <= 1.5 * pitch_px
    indices = np.flatnonzero(keep)

    if len(indices) > 16000:
        indices = indices[np.argsort(strengths[indices], kind="stable")[-16000:]]

    centers = np.stack(
        (sum_x[indices] / mass[indices], sum_y[indices] / mass[indices]), axis=-1
    )
    return centers, strengths[indices]


def detect_uv_centroids(
    image: np.ndarray, pitch_px: float, *, mode: str = "peaks"
) -> tuple[np.ndarray, np.ndarray]:
    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3 or not 3 <= pitch_px <= 100:
        raise ValueError("UV centroid refinement needs RGB and a resolved marker pitch")

    if mode not in {"peaks", "components"}:
        raise ValueError("Centroid mode must be peaks or components")

    green = image[:, :, 1]
    narrow = cv2.GaussianBlur(green, (0, 0), 0.6)
    broad = cv2.GaussianBlur(green, (0, 0), np.clip(pitch_px / 4, 1.2, 6.0))
    contrast = narrow - broad
    paper = (image[:, :, 2] > 0.4) & (green > 0.06)
    levels = contrast[paper]

    if not len(levels):
        return np.empty((0, 2)), np.empty(0)

    threshold = max(0.01, 0.2 * float(np.quantile(levels, 0.9)))

    if mode == "components":
        return _contrast_component_centroids(contrast, paper, threshold, pitch_px)

    window = max(3, int(pitch_px * 0.4) | 1)
    maxima = cv2.dilate(contrast, np.ones((window, window), np.uint8))
    selected = paper & (contrast >= maxima) & (contrast >= threshold)
    _, _, _, centers = cv2.connectedComponentsWithStats(selected.astype(np.uint8))
    centers = np.rint(centers[1:]).astype(int)

    if not len(centers):
        return np.empty((0, 2)), np.empty(0)

    strengths = contrast[centers[:, 1], centers[:, 0]]

    if len(centers) > 16000:
        keep = np.argsort(strengths)[-16000:]
        centers = centers[keep]
        strengths = strengths[keep]

    delta_y, delta_x = np.mgrid[-3:4, -3:4]
    x = centers[:, 0, None, None] + delta_x
    y = centers[:, 1, None, None] + delta_y
    x = np.clip(x, 0, image.shape[1] - 1)
    y = np.clip(y, 0, image.shape[0] - 1)
    weight = np.maximum(contrast[y, x] - threshold / 2, 0.0)
    denominator = np.maximum(weight.sum(axis=(1, 2)), 1e-12)
    refined = (
        np.stack(
            ((weight * x).sum(axis=(1, 2)), (weight * y).sum(axis=(1, 2))), axis=-1
        )
        / denominator[:, None]
    )
    # Several raw local maxima can converge to the same fluorescent spot.
    return merge_close_centroids(refined, strengths, radius_px=0.25 * pitch_px)


def uv_paper_mask(image: np.ndarray) -> np.ndarray:
    image = as_float_image(image)
    candidate = ((image[:, :, 2] > 0.4) & (image[:, :, 1] > 0.06)).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(
        candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    mask = np.zeros(candidate.shape, dtype=np.uint8)

    if contours:
        contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(contour) > 0.01 * mask.size:
            cv2.drawContours(mask, [contour], -1, 1, thickness=cv2.FILLED)

    return mask.astype(bool)


def sample_mask(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    integer = np.rint(points).astype(int)
    inside = (
        (integer[:, 0] >= 0)
        & (integer[:, 0] < mask.shape[1])
        & (integer[:, 1] >= 0)
        & (integer[:, 1] < mask.shape[0])
    )
    values = np.zeros(len(points), dtype=bool)
    values[inside] = mask[integer[inside, 1], integer[inside, 0]]
    return values


def _contour_reference(
    markers: np.ndarray,
    relative: np.ndarray,
    directions: np.ndarray,
    dense_shape: tuple[int, int],
    origin: tuple[int, int],
    paper_mask: np.ndarray | None,
    paper_distance: np.ndarray | None,
    orientation_verified: bool,
) -> tuple[bool, list[dict]]:
    extent = np.ptp(relative, axis=0)

    if (
        paper_mask is None
        or not orientation_verified
        or np.any(extent < np.asarray(dense_shape) - 1)
    ):
        return False, []

    absolute = relative + np.asarray(origin)
    in_grid = ((absolute >= 0) & (absolute < np.asarray(dense_shape))).all(axis=-1)

    if np.mean(in_grid) < 0.95:
        return False, []

    integer = np.rint(markers).astype(int)
    integer[:, 0] = np.clip(integer[:, 0], 0, paper_mask.shape[1] - 1)
    integer[:, 1] = np.clip(integer[:, 1], 0, paper_mask.shape[0] - 1)
    margin = paper_distance[integer[:, 1], integer[:, 0]]
    report = []

    for axis in range(2):
        for boundary, sign in ((0, -1), (dense_shape[axis] - 1, 1)):
            selected = (absolute[:, axis] == boundary) & in_grid
            points = markers[selected]
            vector = directions[selected, axis]
            pitch = np.maximum(np.linalg.norm(vector, axis=-1), 1e-8)
            normalized_margin = margin[selected] / pitch
            # The published UVDoc pattern places its outer dot centers about
            # one quarter of a pitch from the paper edge. A candidate one row
            # inward must not pass as the outermost printed row.
            outward = sample_mask(paper_mask, points + sign * vector)
            inward = sample_mask(paper_mask, points - sign * vector)
            supported = (
                (normalized_margin > 0.1)
                & (normalized_margin < 1.0)
                & ~outward
                & inward
            )
            tangential = absolute[selected, 1 - axis]
            count = len(np.unique(tangential))
            supported_count = len(np.unique(tangential[supported]))
            fraction = supported_count / count if count else 0.0
            verified = count >= 0.5 * dense_shape[1 - axis] and fraction >= 0.75
            report.append(
                {
                    "axis": axis,
                    "boundary": boundary,
                    "unique_markers": count,
                    "supported_fraction": fraction,
                    "verified": verified,
                }
            )

    return all(side["verified"] for side in report), report


def _contour_origin_candidates(
    relative: np.ndarray,
    dense_shape: tuple[int, int],
) -> tuple[list[tuple[int, int]], bool]:
    """Enumerate every full-grid window supported by both opposite sides.

    Learned anchor votes cannot establish uniqueness: they may omit the true
    integer translation. Excessively many candidates leave the origin unproved.
    """
    axis_origins = []

    for axis, size in enumerate(dense_shape):
        values, inverse = np.unique(relative[:, axis], return_inverse=True)
        boundary_counts = np.array(
            [
                len(np.unique(relative[inverse == index, 1 - axis]))
                for index in range(len(values))
            ]
        )
        minimum_boundary_count = 0.5 * dense_shape[1 - axis]
        sorted_coordinates = np.sort(relative[:, axis])
        origins = []

        for index, start in enumerate(values):
            end = start + size - 1
            end_index = np.searchsorted(values, end)

            if (
                boundary_counts[index] < minimum_boundary_count
                or end_index == len(values)
                or values[end_index] != end
                or boundary_counts[end_index] < minimum_boundary_count
            ):
                continue

            lower = np.searchsorted(sorted_coordinates, start, side="left")
            upper = np.searchsorted(sorted_coordinates, end, side="right")

            if upper - lower >= 0.95 * len(relative):
                origins.append(-int(start))

        axis_origins.append(origins)

    if len(axis_origins[0]) * len(axis_origins[1]) > 4096:
        return [], False

    return (
        sorted((row, column) for row in axis_origins[0] for column in axis_origins[1]),
        True,
    )


class _IntegerGridComponents:
    def __init__(self, count: int) -> None:
        self.parent = np.arange(count)
        self.rank = np.zeros(count, dtype=int)
        self.offset = np.zeros((count, 2), dtype=int)

    def find(self, index: int) -> tuple[int, np.ndarray]:
        parent = int(self.parent[index])

        if parent != index:
            root, delta = self.find(parent)
            self.offset[index] += delta
            self.parent[index] = root

        return int(self.parent[index]), self.offset[index].copy()

    def connect(self, first: int, second: int, shift: np.ndarray) -> bool:
        first_root, first_offset = self.find(first)
        second_root, second_offset = self.find(second)

        if first_root == second_root:
            return np.array_equal(second_offset - first_offset, shift)

        difference = first_offset + shift - second_offset

        if self.rank[first_root] < self.rank[second_root]:
            self.parent[first_root] = second_root
            self.offset[first_root] = -difference
        else:
            self.parent[second_root] = first_root
            self.offset[second_root] = difference

            if self.rank[first_root] == self.rank[second_root]:
                self.rank[first_root] += 1

        return True


def _coded_component_origin(markers, relative, anchors, dense_shape):
    origin, report = coded_reference_origin(markers, relative, anchors, dense_shape)

    if origin is not None:
        aligned = relative + np.asarray(origin)
        in_window = ((aligned >= 0) & (aligned < np.asarray(dense_shape))).all(axis=-1)

        if in_window.mean() < 0.95:
            report["verified"] = False
            report["reason"] = "component exceeds the declared pattern"
            return None, report

    return origin, report


def _repair_reference_constraints(
    markers, edges, roots, coordinates, anchors, dense_shape
):
    """Reconsider inconsistent edges only when geometry and reference support improve.

    Absolute probe constraints guide a temporary potential union-find. Physical
    connectivity is tracked separately using real edges, so reference seeds
    cannot join disconnected islands. The final origin proof remains unchanged.
    """
    report = {
        "enabled": True,
        "repaired_components": 0,
        "seeded_reference_ids": [],
        "components": [],
    }
    original_groups = defaultdict(list)

    for index, root in enumerate(roots):
        original_groups[int(root)].append(index)

    pending = set()

    for root, indices in original_groups.items():
        if len(indices) < 6:
            continue

        origin, _ = _coded_component_origin(
            markers[indices], coordinates[indices], anchors, dense_shape
        )

        if origin is None:
            pending.add(root)

    if not pending:
        return roots, coordinates, report

    probes = [
        probe
        for probe in match_reference_probes(markers, anchors, dense_shape)
        if len(probe.marker_indices) >= 3
        and len(np.unique(probe.marker_indices)) == len(probe.marker_indices)
    ]
    potential = _IntegerGridComponents(len(markers) + 1)
    physical = _IntegerGridComponents(len(markers))
    seeded_ids = set()

    for probe in probes:
        for index, nominal in zip(probe.marker_indices, probe.nominal_rc, strict=True):
            if int(roots[index]) not in pending:
                continue

            if not potential.connect(len(markers), int(index), nominal):
                report["reason"] = "conflicting absolute probe constraints"
                return roots, coordinates, report

            seeded_ids.add(probe.identifier)

    report["seeded_reference_ids"] = sorted(seeded_ids)

    if len(seeded_ids) < 2:
        report["reason"] = "fewer than two decoded IDs constrain unresolved components"
        return roots, coordinates, report

    baseline_score = defaultdict(float)
    candidate_score = defaultdict(float)

    for residual, first, second, axis, step in sorted(edges):
        root = int(roots[first])

        if root not in pending:
            continue

        shift = np.zeros(2, dtype=int)
        shift[axis] = step
        weight = 1.0 - residual

        if np.array_equal(coordinates[second] - coordinates[first], shift):
            baseline_score[root] += weight

        if potential.connect(first, second, shift):
            physical.connect(first, second, shift)
            candidate_score[root] += weight

    candidate_roots = roots.copy()
    candidate_coordinates = coordinates.copy()
    candidate_groups = defaultdict(lambda: defaultdict(list))

    for root in pending:
        for index in original_groups[root]:
            candidate_root, candidate_coordinates[index] = physical.find(index)
            candidate_roots[index] = candidate_root
            candidate_groups[root][candidate_root].append(index)

    repaired = set()

    for root in sorted(pending):
        verified_markers = 0

        for indices in candidate_groups[root].values():
            if len(indices) < 6:
                continue

            origin, _ = _coded_component_origin(
                markers[indices], candidate_coordinates[indices], anchors, dense_shape
            )

            if origin is not None:
                verified_markers += len(indices)

        improved = (
            candidate_score[root] > baseline_score[root] + 1e-9 and verified_markers > 0
        )
        report["components"].append(
            {
                "markers": len(original_groups[root]),
                "baseline_geometric_edge_weight": baseline_score[root],
                "candidate_geometric_edge_weight": candidate_score[root],
                "candidate_reference_verified_markers": verified_markers,
                "repaired": bool(improved),
            }
        )

        if improved:
            repaired.add(root)

    if not repaired:
        return roots, coordinates, report

    merged_roots = np.empty_like(roots)
    merged_coordinates = coordinates.copy()
    labels = {}

    for index, root_value in enumerate(roots):
        root = int(root_value)

        if root in repaired:
            key = ("repaired", int(candidate_roots[index]))
            merged_coordinates[index] = candidate_coordinates[index]
        else:
            key = ("baseline", root)

        if key not in labels:
            labels[key] = len(labels)

        merged_roots[index] = labels[key]

    report["repaired_components"] = len(repaired)
    return merged_roots, merged_coordinates, report


def _optimize_cycle_components(
    markers: np.ndarray,
    edges: list[tuple[float, int, int, int, int]],
    roots: np.ndarray,
    coordinates: np.ndarray,
    coded_anchors: list[CodedAnchor],
    dense_shape: tuple[int, int],
) -> tuple[np.ndarray, dict]:
    """Accept all-edge proposals only with better geometry and unchanged proof."""
    from oneshotscan.markers.cycle_consensus import propose_integer_coordinates

    updated = coordinates.copy()
    reports = []
    optimized = 0

    if len(coded_anchors) < 2:
        return updated, {"enabled": True, "optimized_components": 0, "components": []}

    for root in np.unique(roots):
        members = np.flatnonzero(roots == root)

        if len(members) < 6:
            continue

        lookup = {int(index): offset for offset, index in enumerate(members)}
        local_edges = [
            (residual, lookup[first], lookup[second], axis, step)
            for residual, first, second, axis, step in edges
            if first in lookup and second in lookup
        ]

        if not local_edges:
            continue

        candidate, proposal = propose_integer_coordinates(
            coordinates[members], local_edges
        )

        if proposal["changed_nodes"] == 0:
            continue

        origin, reference = _coded_component_origin(
            markers[members], candidate, coded_anchors, dense_shape
        )
        improved = (
            proposal["candidate_geometric_edge_weight"]
            > proposal["baseline_geometric_edge_weight"] + 1e-9
        )
        accepted = bool(improved and origin is not None)
        reports.append(
            {
                "physical_root": int(root),
                "physical_component_nodes": len(members),
                **proposal,
                "candidate_reference_verified": origin is not None,
                "candidate_reference": reference,
                "accepted": accepted,
            }
        )

        if accepted:
            updated[members] = candidate
            optimized += 1

    return updated, {
        "enabled": True,
        "optimized_components": optimized,
        "physical_components_joined": False,
        "components": reports,
    }


def _material_directions(
    coarse_xy: np.ndarray,
    neighbors_px: np.ndarray | None,
    spec: GridSpec,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    *,
    neighbors_are_local: bool = False,
) -> np.ndarray:
    grid = coarse_xy.reshape(spec.rows, spec.cols, 2)

    if neighbors_px is None:
        row_direction, column_direction = np.gradient(grid, axis=(0, 1))
    else:
        neighbors = np.asarray(neighbors_px, dtype=float)

        if neighbors.shape != (spec.count, 4) or not np.isfinite(neighbors).all():
            raise ValueError("Learned directions must be finite right/down vectors")

        neighbors = neighbors.reshape(spec.rows, spec.cols, 4)
        column_direction = neighbors[:, :, :2].copy()
        row_direction = neighbors[:, :, 2:].copy()
        if not neighbors_are_local:
            column_direction[:, -1] = column_direction[:, -2]
            row_direction[-1] = row_direction[-2]

    row_direction = row_direction / np.diff(selected_rows).mean()
    column_direction = column_direction / np.diff(selected_columns).mean()
    return np.stack((row_direction, column_direction), axis=-2).reshape(-1, 2, 2)


def observed_material_directions(
    markers: np.ndarray,
    learned_directions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine local pitch only where opposite observed neighbors agree.

    A coarse vector spans several printed dots. Its mean pitch can skip a dot
    near a compressed fold. Opposite short displacements provide a local
    estimate without treating a missing dot as a doubled material step.
    """
    markers = np.asarray(markers, dtype=float)
    learned = np.asarray(learned_directions, dtype=float)

    if (
        markers.ndim != 2
        or markers.shape[1:] != (2,)
        or learned.shape != (len(markers), 2, 2)
        or not np.isfinite(markers).all()
        or not np.isfinite(learned).all()
    ):
        raise ValueError("Local spacing needs finite markers and two directions")

    refined = learned.copy()
    updated = np.zeros((len(markers), 2), dtype=bool)

    if len(markers) < 3:
        return refined, updated

    distances, nearest = cKDTree(markers).query(markers, k=min(17, len(markers)))
    displacement = markers[nearest[:, 1:]] - markers[:, None]
    distances = distances[:, 1:]
    unit = displacement / np.maximum(distances[..., None], 1e-8)
    pitch = np.linalg.norm(learned, axis=-1)
    learned_unit = learned / np.maximum(pitch[..., None], 1e-8)
    minimum_alignment = np.cos(np.deg2rad(35.0))

    for axis in range(2):
        alignment = np.sum(unit * learned_unit[:, axis, None], axis=-1)
        plausible = (distances > 0.3 * pitch[:, axis, None]) & (
            distances < 1.8 * pitch[:, axis, None]
        )
        positive = np.where(
            plausible & (alignment > minimum_alignment), distances, np.inf
        ).argmin(axis=-1)
        negative = np.where(
            plausible & (alignment < -minimum_alignment), distances, np.inf
        ).argmin(axis=-1)
        index = np.arange(len(markers))
        forward_unit = unit[index, positive]
        backward_unit = unit[index, negative]
        local_pitch = np.minimum(distances[index, positive], distances[index, negative])
        straight = np.sum(forward_unit * backward_unit, axis=-1) < -0.9
        valid = (
            plausible[index, positive]
            & plausible[index, negative]
            & (alignment[index, positive] > minimum_alignment)
            & (alignment[index, negative] < -minimum_alignment)
            & straight
            & (local_pitch > 0.35 * pitch[:, axis])
        )
        direction = forward_unit - backward_unit
        direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
        refined[valid, axis] = direction[valid] * local_pitch[valid, None]
        updated[:, axis] = valid

    # Boundary dots lack an opposite neighbor. Accept a one-sided estimate
    # only when that neighbor has independent two-sided support at this pitch.
    supported = updated.copy()

    for axis in range(2):
        alignment = np.sum(unit * learned_unit[:, axis, None], axis=-1)
        sign = np.sign(alignment)
        candidate = displacement * sign[..., None]
        neighbor_field = refined[nearest[:, 1:], axis]
        neighbor_pitch = np.linalg.norm(neighbor_field, axis=-1)
        residual = np.linalg.norm(candidate - neighbor_field, axis=-1)
        plausible = (
            supported[nearest[:, 1:], axis]
            & (np.abs(alignment) > minimum_alignment)
            & (distances > 0.35 * pitch[:, axis, None])
            & (distances < 1.8 * pitch[:, axis, None])
            & (residual < 0.25 * neighbor_pitch)
        )
        chosen = np.where(plausible, distances, np.inf).argmin(axis=-1)
        index = np.arange(len(markers))
        valid = ~supported[:, axis] & plausible[index, chosen]
        refined[valid, axis] = candidate[index[valid], chosen[valid]]
        updated[valid, axis] = True

    determinant = np.linalg.det(refined)
    learned_determinant = np.linalg.det(learned)
    magnitude = np.prod(np.linalg.norm(refined, axis=-1), axis=-1)
    stable = (np.abs(determinant) > 0.2 * magnitude) & (
        determinant * learned_determinant > 0
    )
    refined[~stable] = learned[~stable]
    updated[~stable] = False
    return refined, updated


def match_marker_grid(
    markers: np.ndarray,
    strengths: np.ndarray,
    coarse_xy: np.ndarray,
    spec: GridSpec,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    dense_shape: tuple[int, int],
    *,
    neighbors_px: np.ndarray | None = None,
    neighbors_are_local: bool = False,
    marker_directions_px: np.ndarray | None = None,
    maximum_link_error: float = 0.45,
    refine_spacing: bool = True,
    paper_mask: np.ndarray | None = None,
    orientation_verified: bool = False,
    coded_anchors: list[CodedAnchor] | None = None,
    constrain_references: bool = False,
    optimize_cycles: bool = False,
) -> MarkerGraphResult:
    markers = np.asarray(markers, dtype=float)
    strengths = np.asarray(strengths, dtype=float)
    coarse_xy = np.asarray(coarse_xy, dtype=float)
    selected_rows = np.asarray(selected_rows, dtype=int)
    selected_columns = np.asarray(selected_columns, dtype=int)

    if (
        markers.ndim != 2
        or markers.shape[1:] != (2,)
        or strengths.shape != (len(markers),)
        or coarse_xy.shape != (spec.count, 2)
        or selected_rows.shape != (spec.rows,)
        or selected_columns.shape != (spec.cols,)
        or not np.isfinite(markers).all()
        or not np.isfinite(strengths).all()
        or not np.isfinite(coarse_xy).all()
        or not 0 < maximum_link_error < 0.5
        or any(size < 2 for size in dense_shape)
        or np.any(np.diff(selected_rows) <= 0)
        or np.any(np.diff(selected_columns) <= 0)
        or selected_rows[0] < 0
        or selected_columns[0] < 0
        or selected_rows[-1] >= dense_shape[0]
        or selected_columns[-1] >= dense_shape[1]
    ):
        raise ValueError("Invalid marker-grid matching inputs")

    if marker_directions_px is not None:
        marker_directions_px = np.asarray(marker_directions_px, dtype=float)

        if (
            marker_directions_px.shape != (len(markers), 2, 2)
            or not np.isfinite(marker_directions_px).all()
        ):
            raise ValueError(
                "Per-marker directions must be finite row/column xy vectors"
            )

    if coded_anchors is not None and (
        dense_shape != (89, 61)
        or any(not isinstance(anchor, CodedAnchor) for anchor in coded_anchors)
        or len({anchor.identifier for anchor in coded_anchors}) != len(coded_anchors)
    ):
        raise ValueError("Coded references need unique known IDs and the 89x61 profile")

    if optimize_cycles and coded_anchors is None:
        raise ValueError("Cycle optimization requires independent coded references")

    paper_distance = None

    if paper_mask is not None:
        paper_mask = np.asarray(paper_mask, dtype=bool)

        if paper_mask.ndim != 2 or min(paper_mask.shape) < 2:
            raise ValueError("Paper reference must be a two-dimensional mask")

        paper_distance = cv2.distanceTransform(
            paper_mask.astype(np.uint8), cv2.DIST_L2, 5
        )

    dense_xy = np.full((*dense_shape, 2), np.nan)
    dense_confidence = np.zeros(dense_shape)
    origin_verified = np.zeros(dense_shape, dtype=bool)
    component_report = []
    repair_report = {"enabled": constrain_references, "repaired_components": 0}
    cycle_report = {"enabled": optimize_cycles, "optimized_components": 0}
    inconsistent_links = 0
    accepted_links = 0
    updated_directions = 0

    if len(markers):
        directions = _material_directions(
            coarse_xy,
            neighbors_px,
            spec,
            selected_rows,
            selected_columns,
            neighbors_are_local=neighbors_are_local,
        )
        if marker_directions_px is None:
            closest_coarse = cKDTree(coarse_xy).query(markers)[1]
            local_directions = directions[closest_coarse]
        else:
            local_directions = marker_directions_px.copy()

        if refine_spacing:
            local_directions, updated = observed_material_directions(
                markers, local_directions
            )
            updated_directions = int(updated.sum())

        tree = cKDTree(markers)
        edges = []

        for axis in range(2):
            vector = local_directions[:, axis]
            pitch = np.maximum(np.linalg.norm(vector, axis=-1), 1e-8)

            for step in (1, 2):
                forward_distance, forward = tree.query(markers + step * vector)
                backward_distance, backward = tree.query(markers - step * vector)
                mutual = backward[forward] == np.arange(len(markers))
                valid = (
                    mutual
                    & (forward != np.arange(len(markers)))
                    & (forward_distance < maximum_link_error * pitch)
                    & (backward_distance[forward] < maximum_link_error * pitch[forward])
                )
                residual = np.maximum(
                    forward_distance / pitch,
                    backward_distance[forward] / pitch[forward],
                )

                for first in np.flatnonzero(valid):
                    edges.append(
                        (
                            float(residual[first] + 0.1 * (step - 1)),
                            int(first),
                            int(forward[first]),
                            axis,
                            step,
                        )
                    )

        components = _IntegerGridComponents(len(markers))

        for _, first, second, axis, step in sorted(edges):
            shift = np.zeros(2, dtype=int)
            shift[axis] = step

            if components.connect(first, second, shift):
                accepted_links += 1
            else:
                inconsistent_links += 1

        roots = np.empty(len(markers), dtype=int)
        coordinates = np.empty((len(markers), 2), dtype=int)
        members = defaultdict(list)

        for index in range(len(markers)):
            roots[index], coordinates[index] = components.find(index)
            members[int(roots[index])].append(index)

        if (
            constrain_references
            and coded_anchors is not None
            and len(coded_anchors) >= 2
        ):
            roots, coordinates, repair_report = _repair_reference_constraints(
                markers, edges, roots, coordinates, coded_anchors, dense_shape
            )
            members = defaultdict(list)

            for index, root in enumerate(roots):
                members[int(root)].append(index)

        if optimize_cycles:
            coordinates, cycle_report = _optimize_cycle_components(
                markers, edges, roots, coordinates, coded_anchors, dense_shape
            )

        expected = np.stack(
            np.meshgrid(selected_rows, selected_columns, indexing="ij"), axis=-1
        ).reshape(-1, 2)
        anchor_distance, closest_marker = tree.query(coarse_xy)
        median_pitch = float(np.median(np.linalg.norm(directions, axis=-1)))
        votes = defaultdict(list)

        for nominal, nearest, distance in zip(
            expected, closest_marker, anchor_distance, strict=True
        ):
            if distance <= 0.75 * median_pitch:
                origin = tuple((nominal - coordinates[nearest]).tolist())
                votes[int(roots[nearest])].append(origin)

        for root, indices in members.items():
            histogram = Counter(votes[root])
            relative = coordinates[indices]
            bounds_origin = -relative.min(axis=0)
            ordered = histogram.most_common()

            origin = tuple(map(int, bounds_origin))
            support = 0
            fraction = 0.0
            tied = True

            if ordered:
                origin, support = ordered[0]
                fraction = support / sum(histogram.values())
                tied = len(ordered) > 1 and ordered[1][1] == support

            complete_extent = np.array_equal(
                np.ptp(relative, axis=0), np.asarray(dense_shape) - 1
            )
            candidate_origins = []
            contour_search_exhaustive = False
            boundary_proofs = []

            if (
                paper_mask is not None
                and orientation_verified
                and coded_anchors is None
            ):
                candidate_origins, contour_search_exhaustive = (
                    _contour_origin_candidates(relative, dense_shape)
                )

                for candidate_origin in candidate_origins:
                    verified, sides = _contour_reference(
                        markers[indices],
                        relative,
                        local_directions[indices],
                        dense_shape,
                        candidate_origin,
                        paper_mask,
                        paper_distance,
                        orientation_verified,
                    )

                    if verified:
                        boundary_proofs.append((candidate_origin, sides))

            boundary_verified = contour_search_exhaustive and len(boundary_proofs) == 1
            boundary_report = boundary_proofs[0][1] if boundary_verified else []
            coded_origin = None
            coded_report = {}

            if coded_anchors is not None:
                coded_origin, coded_report = _coded_component_origin(
                    markers[indices], relative, coded_anchors, dense_shape
                )

            component_reference_verified = boundary_verified or coded_origin is not None
            accepted = support >= 2 and fraction >= 0.6 and not tied

            if coded_origin is not None:
                origin = coded_origin
                accepted = True
            elif boundary_verified:
                origin = boundary_proofs[0][0]
                accepted = True
            elif complete_extent and not np.array_equal(origin, bounds_origin):
                accepted = False

            component_report.append(
                {
                    "markers": len(indices),
                    "anchor_votes": sum(histogram.values()),
                    "consensus_votes": support,
                    "consensus_fraction": fraction,
                    "complete_extent": bool(complete_extent),
                    "accepted": accepted,
                    "origin_row_column": list(origin),
                    "boundary_reference_verified": boundary_verified,
                    "boundary_reference": boundary_report,
                    "coded_reference": coded_report,
                    "boundary_origin_candidates": len(candidate_origins),
                    "boundary_origin_search_exhaustive": contour_search_exhaustive,
                }
            )

            if not accepted:
                continue

            absolute = relative + np.asarray(origin)

            for index, (row, column) in zip(indices, absolute, strict=True):
                if not 0 <= row < dense_shape[0] or not 0 <= column < dense_shape[1]:
                    continue

                # Consensus is a heuristic support weight, not a calibrated probability.
                origin_support = 1.0 if component_reference_verified else fraction
                quality = origin_support * float(
                    np.clip(strengths[index] / 0.08, 0.0, 1.0)
                )

                if quality > dense_confidence[row, column]:
                    dense_xy[row, column] = markers[index]
                    dense_confidence[row, column] = quality
                    origin_verified[row, column] = component_reference_verified

    selected_xy = dense_xy[np.ix_(selected_rows, selected_columns)].reshape(-1, 2)
    selected_confidence = dense_confidence[
        np.ix_(selected_rows, selected_columns)
    ].reshape(-1)
    selected_verified = origin_verified[
        np.ix_(selected_rows, selected_columns)
    ].reshape(-1)
    assigned = selected_confidence > 0
    dense_assigned = dense_confidence > 0
    reference_verified = bool(
        dense_assigned.any() and origin_verified[dense_assigned].all()
    )
    diagnostics = {
        "detected_markers": len(markers),
        "assigned_dense_markers": int((dense_confidence > 0).sum()),
        "assigned_coarse_markers": int((selected_confidence > 0).sum()),
        "accepted_direction_links": accepted_links,
        "link_counts_scope": "initial greedy graph before optional reference/cycle repair",
        "reference_constraint_repair": repair_report,
        "cycle_optimization": cycle_report,
        "observed_spacing_updates": updated_directions,
        "direction_source": (
            "dense_learned_field"
            if marker_directions_px is not None
            else "nearest_coarse_node"
        ),
        "rejected_inconsistent_cycles": inconsistent_links,
        "components": component_report,
        "confidence_kind": "uncalibrated geometric consensus and UV contrast support",
        "index_reference_verified": reference_verified,
        "orientation_reference_supplied": bool(orientation_verified),
        "boundary_verified_assigned_fraction": (
            float(selected_verified[assigned].mean())
            if assigned.any() and coded_anchors is None
            else 0.0
        ),
        "reference_verified_assigned_fraction": (
            float(selected_verified[assigned].mean()) if assigned.any() else 0.0
        ),
        "reference_source": (
            "pixel-decoded ArUco IDs and observed outside-dot probes"
            if coded_anchors is not None
            else "orientation plus observed contour/count proof"
        ),
        "coded_reference_ids": (
            [anchor.identifier for anchor in coded_anchors]
            if coded_anchors is not None
            else []
        ),
        "orientation_requirement": "externally known row/column orientation",
    }
    return MarkerGraphResult(
        selected_xy,
        selected_confidence,
        dense_xy,
        dense_confidence,
        origin_verified,
        diagnostics,
    )
