"""Sparse classical fitting of a backward map from image-to-paper predictions."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr


def bilinear_design(uv, grid_hw):
    """Four local coefficients per observation, including the closed page edges."""
    rows, columns = grid_hw
    uv = np.asarray(uv, dtype=float)

    if (
        uv.ndim != 2
        or uv.shape[-1] != 2
        or not np.isfinite(uv).all()
        or ((uv < 0) | (uv > 1)).any()
        or min(rows, columns) < 3
    ):
        raise ValueError(
            "Cloud basis requires finite unit-square UV and a valid lattice"
        )

    pixels = uv * [columns - 1, rows - 1]
    lower = np.floor(pixels).astype(int)
    lower = np.minimum(lower, [columns - 2, rows - 2])
    dx, dy = (pixels - lower).T
    left, top = lower.T
    index = np.stack(
        (
            top * columns + left,
            top * columns + left + 1,
            (top + 1) * columns + left,
            (top + 1) * columns + left + 1,
        ),
        1,
    )
    values = np.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), 1)
    observation = np.repeat(np.arange(len(uv)), 4)
    return sparse.coo_matrix(
        (values.ravel(), (observation, index.ravel())),
        shape=(len(uv), rows * columns),
    ).tocsr()


def curvature_operator(grid_hw):
    rows, columns = grid_hw
    horizontal = sparse.diags(
        (np.ones(columns - 2), -2 * np.ones(columns - 2), np.ones(columns - 2)),
        (0, 1, 2),
        shape=(columns - 2, columns),
    )
    vertical = sparse.diags(
        (np.ones(rows - 2), -2 * np.ones(rows - 2), np.ones(rows - 2)),
        (0, 1, 2),
        shape=(rows - 2, rows),
    )
    return sparse.vstack(
        (
            sparse.kron(sparse.eye(rows), horizontal),
            sparse.kron(vertical, sparse.eye(columns)),
        ),
        format="csr",
    )


def regularize_cloud(
    image_xy, paper_uv, relative_shape, *, grid_hw=(65, 49), smoothing=0.1
):
    """Fit bilinear backward XY/shape fields with a second-difference penalty.

    No page texture is synthesized. Coverage and folds remain the rectifier's
    responsibility. Unsupported page regions must not be counted as observed.
    """
    xy = np.asarray(image_xy, dtype=float)
    uv = np.asarray(paper_uv, dtype=float)
    shape = np.asarray(relative_shape, dtype=float)

    if (
        xy.shape != uv.shape
        or shape.shape != (len(xy), 3)
        or len(xy) < 16
        or not np.isfinite(xy).all()
        or not np.isfinite(shape).all()
        or not np.isfinite(smoothing)
        or smoothing <= 0
    ):
        raise ValueError(
            "Cloud fitting requires matched finite XY/UV/shape observations"
        )

    design = bilinear_design(uv, grid_hw)
    regularizer = curvature_operator(grid_hw)
    augmented = sparse.vstack((design, smoothing * regularizer), format="csr")
    targets = np.concatenate((xy, shape), axis=1)
    rhs = np.vstack((targets, np.zeros((regularizer.shape[0], 5))))
    fits = []
    diagnostics = []

    for channel in range(5):
        fitted = lsqr(augmented, rhs[:, channel], atol=1e-7, btol=1e-7, iter_lim=1000)

        if fitted[1] not in (0, 1, 2, 4, 5):
            raise ValueError(f"Cloud fit did not converge (LSQR status {fitted[1]})")

        fits.append(fitted[0])
        diagnostics.append({"status": fitted[1], "iterations": fitted[2]})

    fitted = np.stack(fits, -1)
    residual = np.linalg.norm(design @ fitted[:, :2] - xy, axis=1)
    field = fitted.reshape(*grid_hw, 5).astype(np.float32)
    return {
        "xy_unit": field[..., :2],
        "shape_canonical": field[..., 2:],
        "diagnostics": {
            "method": "sparse bilinear least squares with second-difference regularization",
            "observations": len(xy),
            "grid_hw": list(grid_hw),
            "smoothing": smoothing,
            "fit_residual_unit_p95": float(np.quantile(residual, 0.95)),
            "solvers": diagnostics,
            "annotation_inputs": False,
        },
    }
