"""Untrained RGB-space unit-normal quadrics and geodesic page coordinates.

The image-formation hypothesis requires uniform diffuse paper and an invertible,
spatially constant RGB lighting transform. Ordinary photographs need not satisfy
it. Orthographic integration and the color-to-normal gauge remain approximations.
"""

import numpy as np
from scipy import sparse
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import lsqr


def quadric_design(colors):
    colors = np.asarray(colors, dtype=float)

    if colors.ndim != 2 or colors.shape[1] != 3 or not np.isfinite(colors).all():
        raise ValueError("Finite RGB triples are required")

    red, green, blue = colors.T
    return np.column_stack(
        (red**2, green**2, blue**2, 2 * red * green, 2 * red * blue, 2 * green * blue)
    )


def fit_color_quadric(colors, *, ridge=1e-6):
    """Fit c.T Q c = 1; positive projection is a declared regularizing prior."""
    colors = np.asarray(colors, dtype=float)
    design = quadric_design(colors)

    if len(colors) < 24 or ridge <= 0 or not np.isfinite(ridge):
        raise ValueError("At least 24 colors and positive regularization are required")

    singular = np.linalg.svd(design, compute_uv=False)

    if singular[-1] <= singular[0] * 1e-10:
        raise ValueError("The RGB unit-quadric design is rank deficient")

    prior_scale = 1 / max(float(np.median(np.sum(colors**2, axis=1))), 1e-8)
    prior = np.array([prior_scale] * 3 + [0.0] * 3)
    augmented = np.vstack((design, np.sqrt(ridge) * np.eye(6)))
    right = np.concatenate((np.ones(len(colors)), np.sqrt(ridge) * prior))
    solution = np.linalg.lstsq(augmented, right, rcond=None)[0]
    rr, gg, bb, rg, rb, gb = solution
    unconstrained = np.array([[rr, rg, rb], [rg, gg, gb], [rb, gb, bb]])
    eigenvalues, axes = np.linalg.eigh(unconstrained)
    floor = max(float(eigenvalues.max()), prior_scale) * 1e-4
    positive_values = np.maximum(eigenvalues, floor)
    square_root = (axes * np.sqrt(positive_values)) @ axes.T
    transformed = colors @ square_root
    lengths = np.linalg.norm(transformed, axis=1)
    directions = transformed / np.maximum(lengths[:, None], 1e-12)
    quadric = square_root @ square_root.T
    diagnostics = {
        "samples": len(colors),
        "design_condition_number": float(singular[0] / singular[-1]),
        "unconstrained_eigenvalues": eigenvalues.tolist(),
        "positive_projection_eigenvalues": positive_values.tolist(),
        "projected_eigenvalues": int(np.count_nonzero(eigenvalues < floor)),
        "unit_constraint_rms_before_projection": float(
            np.sqrt(np.mean((design @ solution - 1) ** 2))
        ),
        "unit_constraint_rms_after_projection": float(
            np.sqrt(np.mean((lengths**2 - 1) ** 2))
        ),
        "ridge": ridge,
        "gauge": "mean direction aligned to chart Z; in-plane rotation selected by curl",
    }
    return directions, quadric, diagnostics


def mean_normal_frame(directions):
    mean = np.mean(directions, axis=0)
    length = np.linalg.norm(mean)

    if length < 1e-8:
        raise ValueError("The color directions have no stable visible hemisphere")

    z_axis = mean / length
    reference = np.eye(3)[np.abs(z_axis).argmin()]
    x_axis = reference - z_axis * np.dot(reference, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def integrate_slopes(horizontal, vertical, x_positions, y_positions):
    horizontal, vertical = np.broadcast_arrays(horizontal, vertical)
    height, width = horizontal.shape
    count = height * width
    rows, columns, values, right = [], [], [], []

    for y in range(height):
        for x in range(width):
            node = y * width + x

            if x + 1 < width:
                row = len(right)
                rows.extend((row, row))
                columns.extend((node, node + 1))
                values.extend((-1.0, 1.0))
                delta = x_positions[x + 1] - x_positions[x]
                right.append(delta * (horizontal[y, x] + horizontal[y, x + 1]) / 2)

            if y + 1 < height:
                row = len(right)
                rows.extend((row, row))
                columns.extend((node, node + width))
                values.extend((-1.0, 1.0))
                delta = y_positions[y + 1] - y_positions[y]
                right.append(delta * (vertical[y, x] + vertical[y + 1, x]) / 2)

    rows.append(len(right))
    columns.append(count // 2)
    values.append(1.0)
    right.append(0.0)
    matrix = sparse.coo_matrix(
        (values, (rows, columns)), shape=(len(right), count)
    ).tocsr()
    solution = lsqr(matrix, right, atol=1e-10, btol=1e-10, iter_lim=4000)

    if solution[1] not in (0, 1, 2):
        raise ValueError("The orthographic color-gradient integration did not converge")

    return solution[0].reshape(height, width), float(solution[3])


def color_height_field(locations, colors, source_mesh, *, edge=33):
    locations = np.asarray(locations, dtype=float)
    source_mesh = np.asarray(source_mesh, dtype=float)
    directions, quadric, fit = fit_color_quadric(colors)
    directions = directions @ mean_normal_frame(directions)

    if (directions[:, 2] < 0.15).any():
        raise ValueError("The fitted colors leave the supported normal hemisphere")

    lower = source_mesh.reshape(-1, 2).min(axis=0)
    upper = source_mesh.reshape(-1, 2).max(axis=0)
    extent = upper - lower

    if (extent <= 0).any() or locations.shape != (len(colors), 2):
        raise ValueError("Color locations and page extents are inconsistent")

    scale = float(extent.max())
    x_positions = np.linspace(0, extent[0] / scale, edge)
    y_positions = np.linspace(0, extent[1] / scale, edge)
    y_grid, x_grid = np.meshgrid(y_positions, x_positions, indexing="ij")
    query = np.stack((x_grid, y_grid), axis=-1) * scale + lower
    slopes = -directions[:, :2] / directions[:, 2:]
    interpolated = LinearNDInterpolator(locations, slopes)(query)
    missing = ~np.isfinite(interpolated).all(axis=-1)
    interpolated[missing] = NearestNDInterpolator(locations, slopes)(query[missing])
    p, q = interpolated[..., 0], interpolated[..., 1]
    py, px = np.gradient(p, y_positions, x_positions)
    qy, qx = np.gradient(q, y_positions, x_positions)
    curl_basis = np.column_stack(((py - qx).ravel(), -(qy + px).ravel()))
    _, axes = np.linalg.eigh(curl_basis.T @ curl_basis)
    cosine, sine = axes[:, 0]
    horizontal = cosine * p - sine * q
    vertical = sine * p + cosine * q
    raw_slope_max = float(np.abs(np.stack((horizontal, vertical))).max())
    horizontal = np.clip(horizontal, -2, 2)
    vertical = np.clip(vertical, -2, 2)
    depth, integration_residual = integrate_slopes(
        horizontal, vertical, x_positions, y_positions
    )
    mesh_locations = (source_mesh - lower) / extent * (edge - 1)
    mesh_height = map_coordinates(
        depth, [mesh_locations[..., 1], mesh_locations[..., 0]], order=1
    )
    fit.update(
        in_plane_rotation_radians=float(np.arctan2(sine, cosine)),
        integrability_curl_rms=float(
            np.sqrt(np.mean((curl_basis @ [cosine, sine]) ** 2))
        ),
        gradient_integration_residual=integration_residual,
        extrapolated_gradient_fraction=float(missing.mean()),
        raw_absolute_slope_maximum=raw_slope_max,
        maximum_absolute_slope=2.0,
        slope_limit_is_a_prior=True,
        height_frame="source pixels divided by detected page long extent",
        image_formation="uncontrolled-photo approximation: constant invertible RGB lighting, uniform diffuse material, zero additive ambient",
        camera_model="orthographic unknown-scale heuristic; no camera calibration supplied",
    )
    return mesh_height * scale, quadric, fit


def geodesic_chart(source_mesh, height):
    """Use opposing-side graph distances; no learned map or material labels."""
    source_mesh = np.asarray(source_mesh, dtype=float)
    height = np.asarray(height, dtype=float)

    if (
        source_mesh.ndim != 3
        or source_mesh.shape[2] != 2
        or height.shape != source_mesh.shape[:2]
    ):
        raise ValueError("A source mesh and one height per vertex are required")

    xyz = np.concatenate((source_mesh, height[..., None]), axis=-1)

    if not np.isfinite(xyz).all() or min(xyz.shape[:2]) < 3:
        raise ValueError("The complete source-height mesh must be finite")

    rows, columns = xyz.shape[:2]
    endpoints, weights = [], []

    for y in range(rows):
        for x in range(columns):
            node = y * columns + x

            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                other_y, other_x = y + dy, x + dx

                if 0 <= other_y < rows and 0 <= other_x < columns:
                    other = other_y * columns + other_x
                    weight = float(np.linalg.norm(xyz[other_y, other_x] - xyz[y, x]))
                    endpoints.extend(((node, other), (other, node)))
                    weights.extend((max(weight, 1e-8),) * 2)

    first, second = np.asarray(endpoints).T
    graph = sparse.coo_matrix(
        (weights, (first, second)), shape=(rows * columns,) * 2
    ).tocsr()
    indices = np.arange(rows * columns).reshape(rows, columns)
    sides = (indices[:, 0], indices[:, -1], indices[0], indices[-1])
    left, right, top, bottom = (
        dijkstra(graph, directed=False, indices=side, min_only=True).reshape(
            rows, columns
        )
        for side in sides
    )
    chart = np.stack((left / (left + right), top / (top + bottom)), axis=-1)
    across = float(np.median(left + right))
    down = float(np.median(top + bottom))
    v, u = np.meshgrid(
        np.linspace(0, 1, rows), np.linspace(0, 1, columns), indexing="ij"
    )
    query = np.stack((u, v), axis=-1)
    source_grid = LinearNDInterpolator(
        chart.reshape(-1, 2), source_mesh.reshape(-1, 2)
    )(query)

    if not np.isfinite(source_grid).all():
        raise ValueError("The geodesic chart does not support the complete page")

    return (
        source_grid,
        across / down,
        {
            "coordinate_definition": "left/(left+right), top/(top+bottom) shortest graph distances",
            "graph_neighbors": 8,
            "aspect_definition": "median opposing-side width distance divided by height distance",
            "metric_approximation": "piecewise straight source-height mesh edges",
            "boundary_extent": "all four detected curved sides retained",
        },
    )
