"""Local printed-grid derivatives from dense UVDoc coordinate annotations."""

import numpy as np

from oneshotscan.geometry.grid import resize_points


def dense_pitch_targets(
    dense_xy: np.ndarray,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    coarse_xy: np.ndarray,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the right/down wire units while replacing secants with derivatives."""
    dense = np.asarray(dense_xy, dtype=float)
    rows = np.asarray(selected_rows)
    columns = np.asarray(selected_columns)

    if (
        dense.ndim != 3
        or dense.shape[-1] != 2
        or rows.ndim != 1
        or columns.ndim != 1
        or min(len(rows), len(columns)) < 2
        or not np.issubdtype(rows.dtype, np.integer)
        or not np.issubdtype(columns.dtype, np.integer)
        or rows[0] < 1
        or columns[0] < 1
        or rows[-1] >= dense.shape[0] - 1
        or columns[-1] >= dense.shape[1] - 1
        or np.any(np.diff(rows) <= 0)
        or np.any(np.diff(columns) <= 0)
        or not np.all(np.diff(rows) == np.diff(rows)[0])
        or not np.all(np.diff(columns) == np.diff(columns)[0])
        or min(*source_hw, *target_hw) < 2
    ):
        raise ValueError("Local pitch needs a regular interior lattice and image sizes")

    selected = dense[np.ix_(rows, columns)].reshape(-1, 2)

    if selected.shape != coarse_xy.shape or not np.allclose(
        selected, coarse_xy, rtol=1e-5, atol=1e-4, equal_nan=True
    ):
        raise ValueError("Dense annotations disagree with the sample coordinates")

    right = 0.5 * (dense[np.ix_(rows, columns + 1)] - dense[np.ix_(rows, columns - 1)])
    down = 0.5 * (dense[np.ix_(rows + 1, columns)] - dense[np.ix_(rows - 1, columns)])
    vectors = np.stack((right, down), axis=-2)
    valid = np.isfinite(vectors).all(axis=-1)
    scale_xy = np.asarray(target_hw[::-1]) / np.asarray(source_hw[::-1])
    nominal_steps = np.array([np.diff(columns)[0], np.diff(rows)[0]])
    vectors = vectors * nominal_steps[:, None] * scale_xy
    targets = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)

    return targets.reshape(-1, 4).astype(np.float32), valid.reshape(-1, 2)


def interior_pitch_supervision(
    dense_xy: np.ndarray,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    source_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Supervise every dot whose derivative avoids UVDoc's contour-adjusted edge."""
    if np.shape(dense_xy) != (89, 61, 2):
        raise ValueError("Dense pitch supervision requires the UVDoc 89x61 annotation")

    rows = np.arange(2, 87)
    columns = np.arange(2, 59)
    xy = np.asarray(dense_xy)[np.ix_(rows, columns)].reshape(-1, 2)
    vectors, mask = dense_pitch_targets(
        dense_xy, rows, columns, xy, source_hw, target_hw
    )
    steps = np.array([np.diff(selected_columns).mean(), np.diff(selected_rows).mean()])

    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("Dense supervision needs positive nominal coarse steps")

    vectors = vectors.reshape(-1, 2, 2) * steps[:, None]
    xy = resize_points(xy, source_hw, target_hw)
    inside = np.isfinite(xy).all(axis=-1)
    inside &= (xy[:, 0] >= 0) & (xy[:, 0] <= target_hw[1] - 1)
    inside &= (xy[:, 1] >= 0) & (xy[:, 1] <= target_hw[0] - 1)
    mask &= inside[:, None]

    return (
        np.nan_to_num(xy).astype(np.float32),
        vectors.reshape(-1, 4).astype(np.float32),
        mask,
    )
