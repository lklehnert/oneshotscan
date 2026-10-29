"""Classical rendering of complete source-coordinate predictions."""

from types import SimpleNamespace

import cv2
import numpy as np

from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.interpolation import BackwardMap, BilinearGridMap
from oneshotscan.geometry.resample import as_float_image, resample_bilinear_tiled
from oneshotscan.pipeline.heuristic_scanner import classical_illumination


def _perimeter(grid):
    return np.concatenate((grid[0], grid[1:, -1], grid[-1, -2::-1], grid[-2:0:-1, 0]))


def _mask_from_grid(grid, source_hw):
    mask = np.zeros(source_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(_perimeter(grid)).astype(np.int32)], 1)
    return mask.astype(bool)


def _output_hw(grid, ratio, maximum_edge):
    height = 1 / ratio
    across = np.linalg.norm(np.diff(grid, axis=1), axis=-1) * (grid.shape[1] - 1)
    down = np.linalg.norm(np.diff(grid, axis=0), axis=-1) * (grid.shape[0] - 1) / height
    density = max(float(np.quantile(across, 0.95)), float(np.quantile(down, 0.95)))
    width = max(32, round(density))
    rows = max(32, round(density * height))

    if max(width, rows) > maximum_edge:
        scale = maximum_edge / max(width, rows)
        width = max(32, round(width * scale))
        rows = max(32, round(rows * scale))

    return rows, width


def render_geometry_prediction(
    photo,
    grid,
    ratio,
    *,
    diagnostics,
    predicted_mask=None,
    maximum_output_edge=4000,
):
    """Retain generated geometry, including unsupported cells, without refitting it."""
    source = as_float_image(photo, copy=False)
    grid = np.asarray(grid, dtype=float)

    if (
        source.ndim != 3
        or source.shape[2] != 3
        or grid.ndim != 3
        or grid.shape[2] != 2
        or min(grid.shape[:2]) < 2
        or not np.isfinite(grid).all()
        or not np.isfinite(ratio)
        or not 0.05 <= ratio <= 20
        or np.abs(grid).max() > max(source.shape[:2]) * 32
        or type(maximum_output_edge) is not int
        or maximum_output_edge < 128
    ):
        raise ValueError(
            "A finite complete geometry grid and positive page proportion are required"
        )

    spec = GridSpec(*grid.shape[:2])
    interpolator = BilinearGridMap.prepare(spec, grid.reshape(-1, 2))

    if not interpolator.cell_valid.any():
        raise ValueError("The predicted geometry has no nonoverlapping valid cells")

    mask = (
        _mask_from_grid(grid, source.shape[:2])
        if predicted_mask is None
        else np.asarray(predicted_mask, dtype=bool)
    )

    if mask.shape != source.shape[:2] or not mask.any():
        raise ValueError(
            "The predicted source-page mask is empty or has the wrong shape"
        )

    output_hw = _output_hw(grid, ratio, maximum_output_edge)
    v, u = np.meshgrid(
        np.linspace(0, 1, output_hw[0]), np.linspace(0, 1, output_hw[1]), indexing="ij"
    )
    mapped = interpolator.sample(v, u)
    valid = mapped.valid.copy()
    valid &= (
        (mapped.xy[..., 0] >= 0)
        & (mapped.xy[..., 0] <= source.shape[1] - 1)
        & (mapped.xy[..., 1] >= 0)
        & (mapped.xy[..., 1] <= source.shape[0] - 1)
    )
    footprint = np.zeros(mask.shape, dtype=np.uint8)

    for row, column in np.argwhere(interpolator.cell_valid):
        corners = grid[
            [row, row, row + 1, row + 1], [column, column + 1, column + 1, column]
        ]
        cv2.fillConvexPoly(footprint, np.rint(corners).astype(np.int32), 1)

    coverage = np.count_nonzero((footprint > 0) & mask) / max(np.count_nonzero(mask), 1)
    map_diagnostics = {
        **mapped.diagnostics,
        "source_hw": list(source.shape[:2]),
        "predicted_mask_footprint_coverage": float(coverage),
        "full_page_extent": "complete generated material domain; no cropping or padding",
    }
    backward = BackwardMap(
        mapped.xy, valid, mapped.support, map_diagnostics, source_mask=mask
    )
    sampled = resample_bilinear_tiled(source, backward)
    backward = BackwardMap(
        mapped.xy, sampled.valid, mapped.support, map_diagnostics, source_mask=mask
    )
    illumination, corrected = classical_illumination(sampled.image, sampled.valid)
    result = {
        "grid": {"xy": grid.astype(np.float32), "diagnostics": dict(diagnostics)},
        "boundary": {"mask": mask},
        "aspect": {"width_over_height": float(ratio)},
        "restoration": SimpleNamespace(
            backward=backward,
            result=sampled,
            illumination=illumination,
            corrected=corrected,
        ),
        "diagnostics": {
            **diagnostics,
            "topology": interpolator.diagnostics,
            "output_hw": list(output_hw),
            "valid_fraction": float(sampled.valid.mean()),
            "illumination_method": "classical bright-pixel envelope in encoded RGB",
        },
    }
    return result
