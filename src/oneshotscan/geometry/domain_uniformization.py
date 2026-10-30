"""Mixed-boundary harmonic coordinates on an RGB-detected image domain.

The conformal modulus describes the source-image silhouette. Perspective and
interior paper deformation can make it differ from the physical page ratio.
"""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve


@dataclass(frozen=True)
class DomainChart:
    source_xy: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    width_over_height: float
    diagnostics: dict


def grid_triangles(grid_hw):
    if (
        not isinstance(grid_hw, (tuple, list))
        or len(grid_hw) != 2
        or any(type(size) is not int or not 3 <= size <= 513 for size in grid_hw)
    ):
        raise ValueError("The domain mesh needs two integer dimensions in 3..513")

    indices = np.arange(np.prod(grid_hw)).reshape(grid_hw)
    upper_left = indices[:-1, :-1].ravel()
    upper_right = indices[:-1, 1:].ravel()
    lower_left = indices[1:, :-1].ravel()
    lower_right = indices[1:, 1:].ravel()
    first = np.column_stack((upper_left, upper_right, lower_right))
    second = np.column_stack((upper_left, lower_right, lower_left))
    return np.concatenate((first, second))


def _stiffness(vertices, triangles):
    points = vertices[triangles]
    first = points[:, 1] - points[:, 0]
    second = points[:, 2] - points[:, 0]
    double_area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]

    if (double_area <= 1e-13).any():
        raise ValueError("The source-domain mesh contains a collapsed or folded face")

    following = np.roll(points, -1, axis=1)
    preceding = np.roll(points, 1, axis=1)
    gradients = (
        np.stack(
            (
                following[..., 1] - preceding[..., 1],
                preceding[..., 0] - following[..., 0],
            ),
            axis=-1,
        )
        / double_area[:, None, None]
    )
    local = (
        np.einsum("fik,fjk->fij", gradients, gradients) * double_area[:, None, None] / 2
    )
    rows = np.repeat(triangles, 3, axis=1).ravel()
    columns = np.tile(triangles, (1, 3)).ravel()
    matrix = sparse.coo_matrix(
        (local.ravel(), (rows, columns)),
        shape=(len(vertices), len(vertices)),
    ).tocsr()
    return matrix, gradients


def _potential(matrix, low, high):
    fixed = np.concatenate((low, high))
    fixed_values = np.concatenate((np.zeros(len(low)), np.ones(len(high))))
    free_mask = np.ones(matrix.shape[0], dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    potential = np.zeros(matrix.shape[0])
    potential[fixed] = fixed_values
    right_hand_side = -(matrix[free][:, fixed] @ fixed_values)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            potential[free] = spsolve(matrix[free][:, free], right_hand_side)
    except (MatrixRankWarning, RuntimeError) as error:
        raise ValueError("The image-domain harmonic solve failed") from error

    if not np.isfinite(potential).all():
        raise ValueError("The image-domain harmonic solution is nonfinite")

    if potential.min() < -1e-8 or potential.max() > 1 + 1e-8:
        raise ValueError("The finite-element potential leaves the unit interval")

    residual = matrix[free] @ potential
    relative_residual = np.linalg.norm(residual) / max(
        np.linalg.norm(right_hand_side), 1e-12
    )
    return potential, float(relative_residual)


def solve_domain_chart(source_grid):
    """Infer harmonic coordinates and the image-domain conformal modulus."""
    source_grid = np.asarray(source_grid, dtype=np.float64)

    if (
        source_grid.ndim != 3
        or source_grid.shape[-1] != 2
        or not np.isfinite(source_grid).all()
    ):
        raise ValueError("A finite H by W by 2 source-domain mesh is required")

    grid_hw = tuple(source_grid.shape[:2])
    triangles = grid_triangles(grid_hw)
    source = source_grid.reshape(-1, 2)
    scale = float(np.ptp(source, axis=0).max())

    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("The source domain has no finite spatial extent")

    normalized = (source - source.mean(axis=0)) / scale
    matrix, gradients = _stiffness(normalized, triangles)
    indices = np.arange(len(source)).reshape(grid_hw)
    across, across_residual = _potential(matrix, indices[:, 0], indices[:, -1])
    down, down_residual = _potential(matrix, indices[0], indices[-1])
    across_energy = float(across @ (matrix @ across))
    down_energy = float(down @ (matrix @ down))

    if min(across_energy, down_energy) <= 0:
        raise ValueError("The domain energy is not positive")

    ratio = float(np.sqrt(down_energy / across_energy))

    if not np.isfinite(ratio) or not 0.05 <= ratio <= 20:
        raise ValueError("The image-domain modulus is ill-conditioned")

    uv = np.column_stack((across, down))
    edges = uv[triangles[:, 1:]] - uv[triangles[:, :1]]
    determinants = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]

    if (determinants <= 1e-13).any():
        raise ValueError("The harmonic chart contains a collapsed or folded face")

    across_gradient = np.einsum("fi,fij->fj", across[triangles], gradients) * ratio
    down_gradient = np.einsum("fi,fij->fj", down[triangles], gradients)
    across_norm = np.sum(across_gradient**2, axis=-1)
    down_norm = np.sum(down_gradient**2, axis=-1)
    mixed = np.sum(across_gradient * down_gradient, axis=-1)
    conformal_residual = np.sqrt(
        (across_norm - down_norm) ** 2 + 4 * mixed**2
    ) / np.maximum(across_norm + down_norm, 1e-15)
    diagnostics = {
        "mesh_hw": list(grid_hw),
        "source_vertices": len(source),
        "triangles": len(triangles),
        "across_energy": across_energy,
        "down_energy": down_energy,
        "energy_reciprocity_residual": abs(across_energy * down_energy - 1),
        "linear_relative_residual": max(across_residual, down_residual),
        "conformal_residual_median": float(np.median(conformal_residual)),
        "conformal_residual_p95": float(np.quantile(conformal_residual, 0.95)),
        "minimum_chart_face_determinant": float(determinants.min()),
        "boundary_conditions": "opposite-side Dirichlet; other sides natural Neumann",
        "aspect_scope": "image-domain modulus; perspective and interior bias remain",
        "uses_surface_or_material_metric": False,
        "geometry_was_clamped": False,
    }
    return DomainChart(source, triangles, uv, ratio, diagnostics)


def backward_domain_grid(chart, output_hw=(89, 61)):
    """Invert the fixed finite-element triangles without refitting their map."""
    if (
        not isinstance(chart, DomainChart)
        or not isinstance(output_hw, (tuple, list))
        or len(output_hw) != 2
        or any(type(size) is not int or not 2 <= size <= 513 for size in output_hw)
    ):
        raise ValueError("Chart inversion requires two integer dimensions in 2..513")

    height, width = output_hw
    result = np.full((height, width, 2), np.nan)
    assigned = np.zeros((height, width), dtype=bool)
    tolerance = 1e-9
    source_tolerance = max(float(np.ptp(chart.source_xy, axis=0).max()), 1) * 1e-7

    for face in chart.triangles:
        triangle = chart.uv[face]
        lower = triangle.min(axis=0) - tolerance
        upper = triangle.max(axis=0) + tolerance
        column_min = max(0, int(np.ceil(lower[0] * (width - 1))))
        column_max = min(width - 1, int(np.floor(upper[0] * (width - 1))))
        row_min = max(0, int(np.ceil(lower[1] * (height - 1))))
        row_max = min(height - 1, int(np.floor(upper[1] * (height - 1))))

        if row_min > row_max or column_min > column_max:
            continue

        rows, columns = np.meshgrid(
            np.arange(row_min, row_max + 1),
            np.arange(column_min, column_max + 1),
            indexing="ij",
        )
        queries = np.column_stack(
            (columns.ravel() / (width - 1), rows.ravel() / (height - 1))
        )
        first, second = triangle[1:] - triangle[0]
        determinant = first[0] * second[1] - first[1] * second[0]

        if not np.isfinite(determinant) or determinant <= 0:
            raise ValueError("A chart face cannot be inverted")

        delta = queries - triangle[0]
        first_weight = (delta[:, 0] * second[1] - delta[:, 1] * second[0]) / determinant
        second_weight = (first[0] * delta[:, 1] - first[1] * delta[:, 0]) / determinant
        weights = np.column_stack(
            (1 - first_weight - second_weight, first_weight, second_weight)
        )
        selected = (weights >= -tolerance).all(axis=1)

        if not selected.any():
            continue

        rows = rows.ravel()[selected]
        columns = columns.ravel()[selected]
        mapped = weights[selected] @ chart.source_xy[face]
        previous = assigned[rows, columns]

        if previous.any():
            disagreement = np.linalg.norm(
                result[rows[previous], columns[previous]] - mapped[previous], axis=-1
            )

            if (disagreement > source_tolerance).any():
                raise ValueError(
                    "Chart triangles overlap with inconsistent source points"
                )

        result[rows, columns] = mapped
        assigned[rows, columns] = True

    if not assigned.all() or not np.isfinite(result).all():
        raise ValueError("The chart inverse does not cover the complete rectangle")

    return result
