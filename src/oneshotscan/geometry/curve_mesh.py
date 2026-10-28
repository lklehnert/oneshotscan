"""Straighten connected curves with a continuous piecewise-affine mesh.

Triangle gradients may jump at a crease. Curve samples constrain their common
output line even when the input curve bends or has a sharp corner. These
constraints alone do not determine absolute paper coordinates.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr
from scipy.spatial import Delaunay

from oneshotscan.geometry.straightening import StraightTrace, unit_lattice


@dataclass(frozen=True)
class CurveMeshConfig:
    grid_hw: tuple[int, int] = (17, 17)
    iterations: int = 4
    membrane: float = 1e-4
    ridge: float = 1e-3
    robust_scale: float = 0.02
    maximum_displacement: float = 0.2
    boundary: str = "sliding"
    direction: str = "unoriented"
    maximum_vertices: int = 16000
    maximum_solver_iterations: int = 4000

    def __post_init__(self):
        coefficients = (
            self.membrane,
            self.ridge,
            self.robust_scale,
            self.maximum_displacement,
        )
        integers = (
            (self.iterations, 1, 20),
            (self.maximum_vertices, 100, 100000),
            (self.maximum_solver_iterations, 1, 20000),
        )

        if (
            len(self.grid_hw) != 2
            or any(
                type(size) is not int or not 5 <= size <= 65 for size in self.grid_hw
            )
            or any(
                type(value) is not int or not low <= value <= high
                for value, low, high in integers
            )
            or any(not math.isfinite(value) or value <= 0 for value in coefficients)
            or self.maximum_displacement > 0.5
            or self.boundary not in {"fixed", "sliding"}
            or self.direction not in {"horizontal", "unoriented"}
        ):
            raise ValueError("Invalid connected-curve mesh configuration")


def _signed_double_area(vertices, triangles):
    positions = vertices[triangles]
    first = positions[:, 1] - positions[:, 0]
    second = positions[:, 2] - positions[:, 0]
    return first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]


def _unit_points(points):
    points = np.asarray(points, dtype=np.float64)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not np.isfinite(points).all()
        or np.any(points < -1e-10)
        or np.any(points > 1 + 1e-10)
    ):
        raise ValueError("Expected finite unit-square points")

    return np.clip(points, 0, 1)


def _barycentric_design(triangulation, points):
    points = _unit_points(points)
    cells = triangulation.find_simplex(points, tol=1e-10)

    if np.any(cells < 0):
        raise ValueError("Curve samples lie outside the mesh")

    transform = triangulation.transform[cells]
    pair = np.einsum("nij,nj->ni", transform[:, :2], points - transform[:, 2])
    weights = np.column_stack((pair, 1 - pair.sum(axis=1)))
    indices = triangulation.simplices[cells]
    rows = np.repeat(np.arange(len(points)), 3)
    return sparse.csr_matrix(
        (weights.ravel(), (rows, indices.ravel())),
        shape=(len(points), len(triangulation.points)),
    )


class CurveMeshWarp:
    """Keep source triangulation connectivity through fitting and inversion."""

    def __init__(self, triangulation, mapped_vertices):
        source = np.asarray(triangulation.points, dtype=np.float64).copy()
        mapped = _unit_points(mapped_vertices).copy()
        triangles = triangulation.simplices.copy()

        if mapped.shape != source.shape:
            raise ValueError("Mapped vertices must match the source mesh")

        original_area = _signed_double_area(source, triangles)
        mapped_area = _signed_double_area(mapped, triangles)

        if np.any(original_area <= 0) or np.any(mapped_area <= 1e-8 * original_area):
            raise ValueError("Curve mesh must preserve triangle orientation")

        for axis in (0, 1):
            for edge in (0.0, 1.0):
                edge_indices = np.flatnonzero(source[:, axis] == edge)
                order = np.argsort(source[edge_indices, 1 - axis])
                edge_indices = edge_indices[order]

                if (
                    len(edge_indices) < 2
                    or not np.allclose(mapped[edge_indices, axis], edge, atol=1e-12)
                    or np.any(np.diff(mapped[edge_indices, 1 - axis]) <= 0)
                    or abs(mapped[edge_indices[0], 1 - axis]) > 1e-12
                    or abs(mapped[edge_indices[-1], 1 - axis] - 1) > 1e-12
                ):
                    raise ValueError(
                        "Curve mesh must cover the complete square boundary"
                    )

        for array in (source, mapped, triangles):
            array.flags.writeable = False

        self.vertices = source
        self.mapped_vertices = mapped
        self.triangles = triangles
        self._triangulation = triangulation

    def forward(self, points):
        return _barycentric_design(self._triangulation, points) @ self.mapped_vertices

    def inverse_grid(self, output_hw):
        """Rasterize inverse triangles without retriangulation or lattice fitting."""
        if (
            len(output_hw) != 2
            or any(type(size) is not int or size < 2 for size in output_hw)
            or math.prod(output_hw) > 40_000_000
        ):
            raise ValueError("Invalid inverse mesh output shape")

        height, width = output_hw
        scale = np.array([width - 1, height - 1], dtype=np.float64)
        output = np.full((height, width, 2), np.nan)
        covered = np.zeros((height, width), dtype=bool)

        for triangle in self.triangles:
            mapped = self.mapped_vertices[triangle]
            source = self.vertices[triangle]
            lower = np.maximum(0, np.ceil(mapped.min(axis=0) * scale - 1e-8)).astype(
                int
            )
            upper = np.minimum(
                scale, np.floor(mapped.max(axis=0) * scale + 1e-8)
            ).astype(int)

            if np.any(lower > upper):
                continue

            rows, columns = np.mgrid[lower[1] : upper[1] + 1, lower[0] : upper[0] + 1]
            points = np.column_stack((columns.ravel(), rows.ravel())) / scale
            edges = (mapped[1:] - mapped[0]).T
            pair = np.linalg.solve(edges, (points - mapped[0]).T).T
            barycentric = np.column_stack((1 - pair.sum(axis=1), pair))
            inside = (barycentric >= -1e-9).all(axis=1)
            selected_rows = rows.ravel()[inside]
            selected_columns = columns.ravel()[inside]
            positions = barycentric[inside] @ source
            already_covered = covered[selected_rows, selected_columns]

            if already_covered.any():
                previous = output[
                    selected_rows[already_covered], selected_columns[already_covered]
                ]

                if not np.allclose(
                    previous, positions[already_covered], atol=1e-7, rtol=0
                ):
                    raise RuntimeError("Mapped triangles overlap inconsistently")

            output[selected_rows, selected_columns] = positions
            covered[selected_rows, selected_columns] = True

        if not covered.all() or not np.isfinite(output).all():
            raise RuntimeError("Inverse curve mesh does not cover the complete page")

        return np.clip(output, 0, 1)


def _membrane_and_mass(triangulation):
    vertices = triangulation.points
    triangles = triangulation.simplices
    positions = vertices[triangles]
    double_area = _signed_double_area(vertices, triangles)
    opposite = np.roll(positions, -1, axis=1) - np.roll(positions, -2, axis=1)
    gradients = np.stack((opposite[..., 1], -opposite[..., 0]), axis=-1)
    gradients /= double_area[:, None, None]
    weighted = gradients * np.sqrt(double_area / 2)[:, None, None]
    rows = np.repeat(np.arange(len(triangles) * 2), 3)
    columns = np.repeat(triangles[:, None, :], 2, axis=1).ravel()
    values = weighted.transpose(0, 2, 1).ravel()
    operator = sparse.csr_matrix(
        (values, (rows, columns)), shape=(2 * len(triangles), len(vertices))
    )
    mass = np.zeros(len(vertices))
    np.add.at(mass, triangles.ravel(), np.repeat(double_area / 6, 3))
    return operator, mass


def _free_components(vertices, boundary):
    on_edge = (vertices == 0) | (vertices == 1)
    free = (
        ~on_edge
        if boundary == "sliding"
        else np.repeat(~on_edge.any(axis=1)[:, None], 2, axis=1)
    )
    corners = on_edge.all(axis=1)
    free[corners] = False
    indices = np.flatnonzero(free.T.ravel())
    return sparse.eye(2 * len(vertices), format="csr")[:, indices]


def _normal_and_center(points, direction):
    center = points.mean(axis=0)

    if direction == "horizontal":
        normal = np.array([0.0, 1.0])
    else:
        _, singular, vectors = np.linalg.svd(points - center, full_matrices=False)

        if singular[0] < 1e-8:
            raise RuntimeError("A fitted curve collapsed to a point")

        normal = vectors[-1]

    return normal, center


def _trace_line(trace, transformed, config):
    if config.direction == "horizontal":
        return _normal_and_center(transformed, "horizontal")

    # Two fixed border samples already determine this curve's output line.
    # A PCA direction from its bent interior can contradict those anchors.
    on_edge = (trace.points == 0) | (trace.points == 1)
    fixed = on_edge.any(axis=1) if config.boundary == "fixed" else on_edge.all(axis=1)
    anchors = trace.points[fixed]

    if len(anchors) >= 2 and np.linalg.norm(np.ptp(anchors, axis=0)) > 1e-6:
        return _normal_and_center(anchors, "unoriented")

    return _normal_and_center(transformed, "unoriented")


def curve_straightness(traces, warp, direction="unoriented"):
    residuals = []

    for trace in traces:
        points = warp.forward(trace.points)
        normal, center = _normal_and_center(points, direction)
        residuals.append((points - center) @ normal)

    distances = np.concatenate(residuals) if residuals else np.zeros(1)
    return {
        "rms": float(np.sqrt(np.mean(distances**2))),
        "p95": float(np.quantile(np.abs(distances), 0.95)),
        "maximum": float(np.abs(distances).max()),
    }


def fit_curve_mesh(traces, config=CurveMeshConfig()):
    """Fit common output lines for complete observed curves, including kinks.

    A first-gradient displacement prior fills unsupported areas. No penalty
    requires matching derivatives across adjacent triangles. Line offsets are
    fitted jointly with vertex displacements; corners fix the coordinate gauge.
    """
    traces = tuple(traces)

    if any(not isinstance(trace, StraightTrace) for trace in traces):
        raise ValueError("Curve fitting requires validated connected traces")

    lattice = unit_lattice(*config.grid_hw).reshape(-1, 2)
    knots = np.concatenate((lattice, *(trace.points for trace in traces)))
    vertices = np.unique(np.round(knots, decimals=12), axis=0)

    if len(vertices) > config.maximum_vertices:
        raise ValueError("Connected curves exceed the configured mesh vertex limit")

    triangulation = Delaunay(vertices)
    identity = CurveMeshWarp(triangulation, vertices)
    current = vertices.copy()
    project = _free_components(vertices, config.boundary)
    designs = [_barycentric_design(triangulation, trace.points) for trace in traces]
    membrane, mass = _membrane_and_mass(triangulation)
    regularizer = sparse.vstack(
        (
            math.sqrt(config.membrane) * membrane,
            sparse.diags(np.sqrt(config.ridge * mass)),
        ),
        format="csr",
    )
    regularizer = sparse.block_diag((regularizer, regularizer), format="csr") @ project
    regularizer = sparse.hstack(
        (regularizer, sparse.csr_matrix((regularizer.shape[0], len(traces)))),
        format="csr",
    )
    original_area = _signed_double_area(vertices, triangulation.simplices)
    solver_stops = []
    fractions = []
    line_offsets = []

    for _ in range(config.iterations if traces else 0):
        rows = []
        targets = []
        centers = []

        for index, (trace, design) in enumerate(zip(traces, designs, strict=True)):
            transformed = design @ current
            normal, center = _trace_line(trace, transformed, config)
            centers.append(float(center @ normal))
            distances = (transformed - center) @ normal
            robust = 1 / np.sqrt(1 + (distances / config.robust_scale) ** 2)
            weights = np.sqrt(trace.confidence * robust / len(trace.points))
            coordinate_rows = (
                sparse.hstack((normal[0] * design, normal[1] * design)) @ project
            )
            offset_rows = sparse.csr_matrix(
                (
                    -np.ones(len(trace.points)),
                    (np.arange(len(trace.points)), np.full(len(trace.points), index)),
                ),
                shape=(len(trace.points), len(traces)),
            )
            rows.append(
                sparse.diags(weights) @ sparse.hstack((coordinate_rows, offset_rows))
            )
            targets.append(weights * ((center - trace.points) @ normal))

        system = sparse.vstack((*rows, regularizer), format="csr")
        target = np.concatenate((*targets, np.zeros(regularizer.shape[0])))
        column_norm = np.sqrt(np.asarray(system.power(2).sum(axis=0)).ravel())
        column_scale = 1 / np.maximum(column_norm, 1e-12)
        result = lsmr(
            system @ sparse.diags(column_scale),
            target,
            atol=1e-9,
            btol=1e-9,
            maxiter=config.maximum_solver_iterations,
        )
        solver_stops.append(int(result[1]))
        solution = result[0] * column_scale
        displacement = (project @ solution[: project.shape[1]]).reshape(2, -1).T
        proposed = vertices + displacement
        fraction = 1.0

        for _ in range(30):
            candidate = current + fraction * (proposed - current)
            candidate_area = _signed_double_area(candidate, triangulation.simplices)
            inside = (candidate >= -1e-12).all() and (candidate <= 1 + 1e-12).all()
            maximum = np.linalg.norm(candidate - vertices, axis=1).max()

            if (
                inside
                and maximum <= config.maximum_displacement
                and np.all(candidate_area > 1e-6 * original_area)
            ):
                try:
                    CurveMeshWarp(triangulation, candidate)
                except ValueError:
                    fraction *= 0.5
                    continue

                current = np.clip(candidate, 0, 1)
                fractions.append(fraction)
                line_offsets = [
                    float(
                        (design @ current).mean(axis=0)
                        @ _trace_line(trace, design @ current, config)[0]
                    )
                    for trace, design in zip(traces, designs, strict=True)
                ]
                break

            fraction *= 0.5
        else:
            raise RuntimeError(
                "Curve-mesh fit could not preserve complete-page topology"
            )

    warp = CurveMeshWarp(triangulation, current)
    return warp, {
        "traces": len(traces),
        "points": sum(len(trace.points) for trace in traces),
        "vertices": len(vertices),
        "triangles": len(triangulation.simplices),
        "boundary": config.boundary,
        "direction": config.direction,
        "initial_straightness": curve_straightness(traces, identity, config.direction),
        "fitted_straightness": curve_straightness(traces, warp, config.direction),
        "minimum_relative_triangle_area": float(
            (
                _signed_double_area(current, triangulation.simplices) / original_area
            ).min()
        ),
        "maximum_displacement": float(np.linalg.norm(current - vertices, axis=1).max()),
        "accepted_step_fractions": fractions,
        "solver_stop_codes": solver_stops,
        "solver_converged": all(code in {0, 1, 2, 4, 5} for code in solver_stops),
        "fitted_line_offsets": line_offsets,
        "absolute_geometry_identified": False,
        "representation": "C0 piecewise affine; derivatives may jump between triangles",
    }
