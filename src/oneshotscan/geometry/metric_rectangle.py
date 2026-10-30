"""Recover rectangular material coordinates from a source-plane metric field.

The two coordinates solve anisotropic Laplace equations with opposite sides
fixed and the remaining sides free. Their Dirichlet energies estimate the page
proportion. A supplied metric is a mathematical input, not an RGB prediction.
"""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve


@dataclass(frozen=True)
class MetricRectangle:
    source_xy: np.ndarray
    material_uv: np.ndarray
    triangles: np.ndarray
    aspect_ratio: float
    diagnostics: dict


@dataclass(frozen=True)
class InvertedMetricMap:
    source_xy: np.ndarray
    supported: np.ndarray
    diagnostics: dict


def tensor_from_log_metric(coefficients):
    """Exponentiate [[a, b], [b, -a]] to obtain a determinant-one SPD tensor."""
    coefficients = np.asarray(coefficients, dtype=float)

    if coefficients.ndim < 1 or coefficients.shape[-1] != 2:
        raise ValueError("Log-metric coefficients must end in two components")

    if not np.isfinite(coefficients).all():
        raise ValueError("Log-metric coefficients must be finite")

    radius = np.linalg.norm(coefficients, axis=-1)

    if (radius > 12).any():
        raise ValueError("Log-metric anisotropy exceeds the supported range")

    factor = np.ones_like(radius)
    np.divide(np.sinh(radius), radius, out=factor, where=radius > 1e-12)
    diagonal = np.cosh(radius)
    a, b = np.moveaxis(coefficients, -1, 0)
    tensor = np.empty((*radius.shape, 2, 2))
    tensor[..., 0, 0] = diagonal + factor * a
    tensor[..., 1, 1] = diagonal - factor * a
    tensor[..., 0, 1] = tensor[..., 1, 0] = factor * b
    return tensor


def log_metric_from_tensor(tensor):
    """Remove local isotropic scale and return two trace-free log coefficients."""
    tensor = np.asarray(tensor, dtype=float)

    if tensor.ndim < 2 or tensor.shape[-2:] != (2, 2):
        raise ValueError("Metric tensors must end in a two by two matrix")

    if not np.isfinite(tensor).all() or not np.allclose(
        tensor, np.swapaxes(tensor, -1, -2), atol=1e-10, rtol=1e-8
    ):
        raise ValueError("Metric tensors must be finite and symmetric")

    values, vectors = np.linalg.eigh(tensor)

    if (values <= 0).any():
        raise ValueError("Metric tensors must be positive definite")

    logarithms = np.log(values)
    logarithms -= logarithms.mean(axis=-1, keepdims=True)
    logarithm = (vectors * logarithms[..., None, :]) @ np.swapaxes(vectors, -1, -2)
    return np.stack((logarithm[..., 0, 0], logarithm[..., 0, 1]), axis=-1)


def rectangular_triangles(shape):
    if (
        len(shape) != 2
        or any(type(size) is not int or size < 2 for size in shape)
        or np.prod(shape) > 300000
    ):
        raise ValueError("A rectangular mesh needs two dimensions of at least two")

    height, width = shape
    rows, columns = np.meshgrid(
        np.arange(height - 1), np.arange(width - 1), indexing="ij"
    )
    first = (rows * width + columns).ravel()
    upper = np.stack((first, first + 1, first + width + 1), axis=1)
    lower = np.stack((first, first + width + 1, first + width), axis=1)
    return np.stack((upper, lower), axis=1).reshape(-1, 3)


def metric_stiffness(source_grid, log_metric):
    """Assemble a piecewise-linear finite-element matrix in source coordinates."""
    source_grid = np.asarray(source_grid, dtype=float)
    log_metric = np.asarray(log_metric, dtype=float)

    if (
        source_grid.ndim != 3
        or source_grid.shape[-1] != 2
        or log_metric.shape != source_grid.shape
        or not np.isfinite(source_grid).all()
    ):
        raise ValueError(
            "Source nodes and log metrics need matching H by W by 2 shapes"
        )

    triangles = rectangular_triangles(source_grid.shape[:2])
    points = source_grid.reshape(-1, 2)[triangles]
    edges = np.stack(
        (points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=-1
    )
    determinant = np.linalg.det(edges)
    edge_scale = np.square(edges).sum(axis=(1, 2))

    if (determinant <= np.maximum(edge_scale * 1e-12, 1e-14)).any():
        raise ValueError("The source mesh has reversed or degenerate triangles")

    # Interpolate in log space so every local tensor remains positive definite.
    coefficients = log_metric.reshape(-1, 2)[triangles].mean(axis=1)
    metric = tensor_from_log_metric(coefficients)
    conductivity = np.linalg.inv(metric)
    gradient = np.linalg.inv(edges)
    gradients = np.concatenate((-gradient.sum(axis=1, keepdims=True), gradient), axis=1)
    local = (determinant / 2)[:, None, None] * (
        gradients @ conductivity @ np.swapaxes(gradients, -1, -2)
    )
    count = source_grid.shape[0] * source_grid.shape[1]
    rows = np.broadcast_to(triangles[:, :, None], local.shape).ravel()
    columns = np.broadcast_to(triangles[:, None, :], local.shape).ravel()
    stiffness = sparse.coo_matrix(
        (local.ravel(), (rows, columns)), shape=(count, count)
    ).tocsr()
    return stiffness, triangles


def _harmonic_coordinate(stiffness, low_side, high_side):
    count = stiffness.shape[0]
    fixed = np.concatenate((low_side, high_side))
    values = np.concatenate((np.zeros(len(low_side)), np.ones(len(high_side))))
    free = np.ones(count, dtype=bool)
    free[fixed] = False
    coordinate = np.zeros(count)
    coordinate[fixed] = values
    right = -(stiffness[free][:, fixed] @ values)

    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        coordinate[free] = spsolve(stiffness[free][:, free], right)

    if not np.isfinite(coordinate).all():
        raise ValueError("The metric-coordinate solve did not produce finite values")

    residual = stiffness @ coordinate
    maximum_residual = float(np.max(np.abs(residual[free]), initial=0))
    energy = float(coordinate @ (stiffness @ coordinate))

    if energy <= 0 or not np.isfinite(energy):
        raise ValueError("Metric-coordinate energy must be finite and positive")

    return coordinate, energy, maximum_residual


def solve_metric_rectangle(source_grid, log_metric):
    """Infer normalized material coordinates and aspect from a complete page mesh."""
    source_grid = np.asarray(source_grid, dtype=float)
    stiffness, triangles = metric_stiffness(source_grid, log_metric)
    height, width = source_grid.shape[:2]
    indices = np.arange(height * width).reshape(height, width)
    u, energy_u, residual_u = _harmonic_coordinate(
        stiffness, indices[:, 0], indices[:, -1]
    )
    v, energy_v, residual_v = _harmonic_coordinate(stiffness, indices[0], indices[-1])
    material = np.stack((u, v), axis=-1)
    points = material[triangles]
    first = points[:, 1] - points[:, 0]
    second = points[:, 2] - points[:, 0]
    signed_area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    diagnostics = {
        "nodes": len(material),
        "triangles": len(triangles),
        "energy_u": energy_u,
        "energy_v": energy_v,
        "energy_product_minus_one": energy_u * energy_v - 1,
        "free_node_maximum_residual": max(residual_u, residual_v),
        "nonpositive_material_triangles": int((signed_area <= 1e-14).sum()),
        "material_coordinate_minimum": material.min(axis=0).tolist(),
        "material_coordinate_maximum": material.max(axis=0).tolist(),
        "aspect_method": "square root of normalized coordinate energy ratio",
        "boundary_conditions": "opposite-side Dirichlet; other sides natural Neumann",
    }
    return MetricRectangle(
        source_grid.copy(),
        material.reshape(height, width, 2),
        triangles,
        float(np.sqrt(energy_v / energy_u)),
        diagnostics,
    )


def invert_metric_rectangle(rectangle, output_hw=(177, 121)):
    """Rasterize the actual material triangles; retain holes and overlap conflicts."""
    rectangular_triangles(output_hw)
    height, width = output_hw
    scale = np.array((width - 1, height - 1))
    material = rectangle.material_uv.reshape(-1, 2) * scale
    source = rectangle.source_xy.reshape(-1, 2)
    mapped = np.zeros((height, width, 2))
    supported = np.zeros((height, width), dtype=bool)
    conflict = np.zeros((height, width), dtype=bool)
    degenerate = 0

    for triangle in rectangle.triangles:
        target = material[triangle]
        edges = np.column_stack((target[1] - target[0], target[2] - target[0]))
        determinant = np.linalg.det(edges)

        if not np.isfinite(determinant) or determinant <= 1e-12:
            degenerate += 1
            continue

        low = np.maximum(np.floor(target.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(target.max(axis=0)).astype(int), scale.astype(int))

        if (high < low).any():
            continue

        x, y = np.meshgrid(
            np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1)
        )
        locations = np.stack((x, y), axis=-1)
        local = (locations - target[0]) @ np.linalg.inv(edges).T
        weights = np.concatenate(
            (1 - local.sum(axis=-1, keepdims=True), local), axis=-1
        )
        inside = (weights >= -1e-9).all(axis=-1)
        candidate = weights @ source[triangle]
        old = mapped[y, x]
        disagreement = np.linalg.norm(old - candidate, axis=-1) > 1e-5
        conflict[y, x] |= inside & supported[y, x] & disagreement
        write = inside & ~supported[y, x]
        mapped[y[write], x[write]] = candidate[write]
        supported[y[inside], x[inside]] = True

    supported &= ~conflict
    diagnostics = {
        "supported_fraction": float(supported.mean()),
        "conflicting_output_nodes": int(conflict.sum()),
        "skipped_degenerate_material_triangles": degenerate,
        "interpolation": "barycentric on the solved mesh; no hole filling",
    }
    return InvertedMetricMap(mapped, supported, diagnostics)
