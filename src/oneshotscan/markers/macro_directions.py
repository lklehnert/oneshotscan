"""Image-observed hierarchical anchors for local printed-grid directions."""

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from oneshotscan.markers.correspondence import grid_observation_support
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.resample import as_float_image


DIRECTION_PROFILE = "observed-hierarchical-inverse-tps-directions-v1"
MACRO_ROWS = np.arange(4, 85, 10)
MACRO_COLUMNS = np.arange(3, 58, 9)


def validate_direction_mode(mode, reference_mode, centroid_mode, spec, rows, columns):
    if mode not in {"neural", "macro-tps"}:
        raise ValueError("Direction mode must be neural or macro-tps")

    if mode == "macro-tps" and (
        reference_mode != "coded"
        or centroid_mode != "components"
        or spec != GridSpec(9, 7)
        or not np.array_equal(rows, MACRO_ROWS)
        or not np.array_equal(columns, MACRO_COLUMNS)
    ):
        raise ValueError(
            "Macro TPS directions require coded references, component centroids "
            "and the hierarchical 9x7 interior profile"
        )


def effective_marker_areas(image, markers, pitch):
    """Measure fluorescent mass/peak area rather than flat-top peak locations."""
    green = image[:, :, 1]
    contrast = cv2.GaussianBlur(green, (0, 0), 0.6) - cv2.GaussianBlur(
        green, (0, 0), np.clip(pitch / 4, 1.2, 6.0)
    )
    paper = (image[:, :, 2] > 0.4) & (green > 0.06)

    if not paper.any() or not len(markers):
        return np.zeros(len(markers))

    threshold = max(0.01, 0.2 * float(np.quantile(contrast[paper], 0.9)))
    count, labels, _, _ = cv2.connectedComponentsWithStats(
        (paper & (contrast >= threshold / 2)).astype(np.uint8)
    )
    y, x = np.nonzero(labels)
    label = labels[y, x]
    weight = np.maximum(contrast[y, x] - threshold / 2, 0)
    mass = np.bincount(label, weights=weight, minlength=count)
    strength = np.zeros(count)
    np.maximum.at(strength, label, contrast[y, x])
    accepted = np.flatnonzero((mass > 1e-8) & (strength >= threshold))
    accepted = accepted[accepted != 0]

    if not len(accepted):
        return np.zeros(len(markers))

    sum_x = np.bincount(label, weights=weight * x, minlength=count)
    sum_y = np.bincount(label, weights=weight * y, minlength=count)
    centers = np.stack(
        (sum_x[accepted] / mass[accepted], sum_y[accepted] / mass[accepted]), axis=-1
    )
    distance, component = cKDTree(centers).query(markers)
    area = mass[accepted] / strength[accepted]
    return np.where(distance <= 0.5, area[component], 0.0)


def observed_macro_hypotheses(
    image, markers, coarse_xy, confidence, coarse_neighbor_vectors_px
):
    """Select enlarged observed dots near geometrically supported CNN indices.

    These are provisional indexed hypotheses, not independent origin proofs.
    The downstream graph must still establish its origin from decoded codes.
    All coordinates use native image pixels. Right/down vectors span the full
    coarse intervals: nine nominal columns and ten nominal rows, respectively.
    They are divided once here to estimate fine-dot pitch, not passed in as
    per-dot directions. The maintained caller requires global topology output.
    """
    vectors = coarse_neighbor_vectors_px.reshape(9, 7, 2, 2).copy()
    # Global topology training does not supervise the outward boundary vectors.
    vectors[:, -1, 0] = vectors[:, -2, 0]
    vectors[-1, :, 1] = vectors[-2, :, 1]
    spacing = vectors / np.array([9, 10])[None, None, :, None]
    node_pitch = np.linalg.norm(spacing, axis=-1).mean(axis=-1).ravel()
    pitch = float(np.median(node_pitch))
    selected = np.zeros(63, dtype=bool)
    centers = np.full((63, 2), np.nan)

    if len(markers) < 3 or not 3 <= pitch <= 100:
        return selected, centers

    areas = effective_marker_areas(image, markers, pitch)
    neighbors = cKDTree(markers).query(markers, k=min(17, len(markers)))[1][:, 1:]
    local_area = np.median(areas[neighbors], axis=-1)
    enlarged = (local_area > 0) & (areas > 2.0 * local_area)
    large_indices = np.flatnonzero(enlarged)

    if not len(large_indices):
        return selected, centers

    provisional = np.isfinite(coarse_xy).all(axis=-1).reshape(9, 7)
    supported, _ = grid_observation_support(
        coarse_xy.reshape(9, 7, 2),
        confidence.reshape(9, 7),
        provisional,
        min_confidence=0.5,
    )
    distance, nearest = cKDTree(markers[enlarged]).query(coarse_xy)
    selected = supported.ravel() & (distance <= 0.35 * node_pitch)
    _, inverse, multiplicity = np.unique(
        nearest, return_inverse=True, return_counts=True
    )
    selected &= multiplicity[inverse] == 1
    return selected, markers[large_indices[nearest]].copy()


def inverse_tps_directions(markers, centers, nominal_rc, image_hw):
    """Invert a local image-to-index Jacobian; assert no links where singular."""
    scale = float(max(image_hw))
    inverse = RBFInterpolator(
        centers / scale,
        nominal_rc.astype(float),
        kernel="thin_plate_spline",
        smoothing=0.0,
    )
    queries = markers / scale
    delta = 0.5 / scale
    derivative_x = inverse(queries + [delta, 0]) - inverse(queries - [delta, 0])
    derivative_y = inverse(queries + [0, delta]) - inverse(queries - [0, delta])
    jacobian = np.stack((derivative_x, derivative_y), axis=-1)
    determinant = np.linalg.det(jacobian)
    stable = np.isfinite(jacobian).all(axis=(1, 2)) & (np.abs(determinant) > 1e-6)
    directions = np.zeros((len(markers), 2, 2))
    # The finite difference spans exactly one native pixel. Each returned row
    # is an image xy displacement for one nominal row or column increment.
    directions[stable] = np.linalg.inv(jacobian[stable]).transpose(0, 2, 1)
    return directions, stable


def observed_macro_directions(
    image, markers, coarse_xy, confidence, coarse_neighbor_vectors_px
):
    """Use native coarse-interval vectors; return per-dot row/column directions."""
    image = as_float_image(image)
    markers = np.asarray(markers, dtype=float)
    coarse_xy = np.asarray(coarse_xy, dtype=float)
    confidence = np.asarray(confidence, dtype=float)
    neighbors = np.asarray(coarse_neighbor_vectors_px, dtype=float)

    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or markers.ndim != 2
        or markers.shape[1:] != (2,)
        or coarse_xy.shape != (63, 2)
        or confidence.shape != (63,)
        or neighbors.shape not in {(63, 4), (63, 2, 2)}
        or not all(
            np.isfinite(value).all()
            for value in (markers, coarse_xy, confidence, neighbors)
        )
        or np.any((confidence < 0) | (confidence > 1))
    ):
        raise ValueError("Macro directions require finite native RGB/grid observations")

    selected, centers = observed_macro_hypotheses(
        image, markers, coarse_xy, confidence, neighbors
    )
    directions = np.zeros((len(markers), 2, 2))
    receipt = {
        "profile": DIRECTION_PROFILE,
        "macro_hypotheses": int(selected.sum()),
        "markers": len(markers),
        "stable_derivatives": 0,
        "hypotheses_are_reference_proofs": False,
        "observed_spacing_refinement": False,
    }

    if selected.sum() < 12:
        return directions, {**receipt, "reason": "fewer than twelve macro hypotheses"}

    nominal = np.stack(
        np.meshgrid(MACRO_ROWS, MACRO_COLUMNS, indexing="ij"), axis=-1
    ).reshape(-1, 2)

    try:
        directions, stable = inverse_tps_directions(
            markers, centers[selected], nominal[selected], image.shape[:2]
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        return directions, {**receipt, "reason": str(error)}

    receipt["stable_derivatives"] = int(stable.sum())
    return directions, receipt
