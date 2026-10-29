"""Whole-deformation exemplar controls with explicit oracle alignment."""

from dataclasses import dataclass
import math

import numpy as np
import torch


UNIT_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)


def page_corners(xy):
    xy = np.asarray(xy, dtype=np.float64)

    if (
        xy.ndim != 3
        or xy.shape[-1] != 2
        or min(xy.shape[:2]) < 2
        or not np.isfinite(xy).all()
    ):
        raise ValueError("A finite complete material-coordinate grid is required")

    return xy[[0, 0, -1, -1], [0, -1, -1, 0]]


def resample_material_grid(xy, grid_hw):
    """Sample all four endpoints of a bilinear annotation field."""
    page_corners(xy)
    xy = np.asarray(xy, dtype=np.float64)

    if len(grid_hw) != 2 or any(type(size) is not int or size < 2 for size in grid_hw):
        raise ValueError("Explicit material-grid height and width are required")

    rows = np.linspace(0, xy.shape[0] - 1, grid_hw[0])
    columns = np.linspace(0, xy.shape[1] - 1, grid_hw[1])
    row0 = np.floor(rows).astype(int)
    column0 = np.floor(columns).astype(int)
    row1 = np.minimum(row0 + 1, xy.shape[0] - 1)
    column1 = np.minimum(column0 + 1, xy.shape[1] - 1)
    row_weight = (rows - row0)[:, None, None]
    column_weight = (columns - column0)[None, :, None]
    upper = (
        xy[row0[:, None], column0[None]] * (1 - column_weight)
        + xy[row0[:, None], column1[None]] * column_weight
    )
    lower = (
        xy[row1[:, None], column0[None]] * (1 - column_weight)
        + xy[row1[:, None], column1[None]] * column_weight
    )
    return upper * (1 - row_weight) + lower * row_weight


def _normalized_points(points):
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=-1).mean()

    if distance <= np.finfo(np.float64).eps:
        raise ValueError("Projective alignment needs distinct page corners")

    scale = math.sqrt(2) / distance
    transform = np.array(
        [
            [scale, 0, -center[0] * scale],
            [0, scale, -center[1] * scale],
            [0, 0, 1],
        ]
    )
    return (points - center) * scale, transform


def corner_homography(source, destination):
    """Fit a float64 projective transformation from four ordered corners."""
    source = np.asarray(source, dtype=np.float64)
    destination = np.asarray(destination, dtype=np.float64)

    if (
        source.shape != (4, 2)
        or destination.shape != (4, 2)
        or not np.isfinite(source).all()
        or not np.isfinite(destination).all()
    ):
        raise ValueError("Four finite paired page corners are required")

    normalized_source, source_transform = _normalized_points(source)
    normalized_destination, destination_transform = _normalized_points(destination)
    system = np.zeros((8, 8), dtype=np.float64)
    values = normalized_destination.reshape(-1)

    for index, ((x, y), (u, v)) in enumerate(
        zip(normalized_source, normalized_destination)
    ):
        system[2 * index] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        system[2 * index + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]

    if np.linalg.cond(system) > 1e12:
        raise ValueError("Page corners do not define a stable homography")

    try:
        parameters = np.linalg.solve(system, values)
    except np.linalg.LinAlgError as error:
        raise ValueError("Page corners do not define a homography") from error

    normalized = np.append(parameters, 1).reshape(3, 3)
    result = np.linalg.solve(destination_transform, normalized @ source_transform)
    norm = np.linalg.norm(result)

    if not np.isfinite(result).all() or norm <= 0:
        raise ValueError("Projective alignment produced an invalid transformation")

    return result / norm


def project_points(xy, homography):
    """Return finite projected coordinates and explicit projective support."""
    xy = np.asarray(xy, dtype=np.float64)
    homography = np.asarray(homography, dtype=np.float64)

    if (
        xy.ndim < 2
        or xy.shape[-1] != 2
        or not np.isfinite(xy).all()
        or homography.shape != (3, 3)
        or not np.isfinite(homography).all()
        or np.linalg.norm(homography) <= 0
    ):
        raise ValueError("Finite XY coordinates and a homography are required")

    homogeneous = np.concatenate((xy, np.ones((*xy.shape[:-1], 1))), axis=-1)
    projected = homogeneous @ homography.T
    denominator = projected[..., 2]
    scale = np.linalg.norm(homography[2])
    supported = np.abs(denominator) > max(scale * 1e-12, 1e-15)
    result = np.full_like(xy, np.nan)
    np.divide(
        projected[..., :2],
        denominator[..., None],
        out=result,
        where=supported[..., None],
    )
    supported &= np.isfinite(result).all(axis=-1)
    return result, supported


def canonical_exemplar(xy, grid_hw, *, quarter_turns=0):
    """Remove a training exemplar's corner projectivity; retain its deformation."""
    page_corners(xy)

    if type(quarter_turns) is not int or quarter_turns not in range(4):
        raise ValueError("Exemplar orientation must be one of four quarter turns")

    rotated = np.rot90(np.asarray(xy, dtype=np.float64), quarter_turns)
    sampled = resample_material_grid(rotated, grid_hw)
    transform = corner_homography(page_corners(sampled), UNIT_CORNERS)
    canonical, supported = project_points(sampled, transform)

    if not supported.all():
        raise ValueError("A training exemplar crosses its projective horizon")

    return canonical


@dataclass
class AtlasOracleMatch:
    """One whole exemplar per capture; no pointwise mixture is permitted."""

    p95_selected_index: int
    p95_selected_errors: np.ndarray
    median_selected_index: int
    median_selected_errors: np.ndarray
    candidate_statistics: np.ndarray


def match_atlas_oracle(
    canonical_bank, reference_xy, image_hw, *, device="cpu", chunk=32
):
    """Select whole exemplars using annotation corners and post-alignment errors.

    This is a representation diagnostic. It has no RGB inference interface.
    Source-outside and projective-pole points retain source-diagonal penalties.
    Cell orientation, cell overlap and page-boundary support are not checked here.
    """
    bank = np.asarray(canonical_bank)
    reference = np.asarray(reference_xy, dtype=np.float64)
    page_corners(reference)

    if (
        bank.ndim != 4
        or bank.shape[1:] != reference.shape
        or not len(bank)
        or not np.isfinite(bank).all()
        or len(image_hw) != 2
        or any(type(size) is not int or size < 2 for size in image_hw)
        or type(chunk) is not int
        or chunk < 1
    ):
        raise ValueError(
            "A finite atlas, matching reference and source frame are required"
        )

    transform = corner_homography(UNIT_CORNERS, page_corners(reference))
    matrix = torch.as_tensor(transform, dtype=torch.float64, device=device)
    expected = torch.as_tensor(reference.reshape(-1, 2), device=device)
    upper = torch.as_tensor(np.asarray(image_hw[::-1]) - 1, device=device)
    penalty = math.hypot(*image_hw)
    threshold = max(np.linalg.norm(transform[2]) * 1e-12, 1e-15)
    statistics = np.empty((len(bank), 2), dtype=np.float64)
    best_p95 = None
    best_median = None
    p95_errors = None
    median_errors = None

    with torch.inference_mode():
        for start in range(0, len(bank), chunk):
            fields = torch.as_tensor(
                bank[start : start + chunk], dtype=torch.float64, device=device
            ).reshape(-1, reference.shape[0] * reference.shape[1], 2)
            numerator = fields @ matrix[:2, :2].T + matrix[:2, 2]
            denominator = fields @ matrix[2, :2] + matrix[2, 2]
            mapped = numerator / denominator[..., None]
            supported = (
                (denominator.abs() > threshold)
                & torch.isfinite(mapped).all(dim=-1)
                & (mapped >= -1e-7).all(dim=-1)
                & (mapped <= upper + 1e-7).all(dim=-1)
            )
            errors = torch.linalg.vector_norm(mapped - expected, dim=-1)
            errors = torch.where(supported, errors, penalty)
            quantiles = torch.tensor([0.5, 0.95], dtype=torch.float64, device=device)
            scores = torch.quantile(errors, quantiles, dim=1).T.cpu().numpy()
            statistics[start : start + len(fields)] = scores

            for offset, (median, p95) in enumerate(scores):
                index = start + offset
                p95_key = (p95, median, index)
                median_key = (median, p95, index)

                if best_p95 is None or p95_key < best_p95:
                    best_p95 = p95_key
                    p95_errors = errors[offset].cpu().numpy().copy()

                if best_median is None or median_key < best_median:
                    best_median = median_key
                    median_errors = errors[offset].cpu().numpy().copy()

    return AtlasOracleMatch(
        p95_selected_index=int(best_p95[2]),
        p95_selected_errors=p95_errors,
        median_selected_index=int(best_median[2]),
        median_selected_errors=median_errors,
        candidate_statistics=statistics,
    )
