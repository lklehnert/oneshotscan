"""Fit a geometric correction from curved traces of otherwise straight content."""

from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import lsmr


@dataclass(frozen=True)
class StraightTrace:
    points: np.ndarray
    confidence: float = 1.0

    def __post_init__(self):
        points = np.asarray(self.points, dtype=np.float64)

        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 5
            or not np.isfinite(points).all()
            or np.any((points < 0) | (points > 1))
            or np.linalg.norm(np.ptp(points, axis=0)) < 1e-6
            or not math.isfinite(self.confidence)
            or not 0 < self.confidence <= 1
        ):
            raise ValueError("A straight-content trace needs finite unit-square points")

        points = points.copy()
        points.flags.writeable = False
        object.__setattr__(self, "points", points)


@dataclass(frozen=True)
class StraighteningConfig:
    grid_hw: tuple[int, int] = (33, 33)
    iterations: int = 4
    smoothness: float = 0.003
    ridge: float = 0.01
    robust_scale: float = 0.003
    maximum_displacement: float = 0.1

    def __post_init__(self):
        coefficients = (
            self.smoothness,
            self.ridge,
            self.robust_scale,
            self.maximum_displacement,
        )

        if (
            len(self.grid_hw) != 2
            or any(
                type(size) is not int or not 5 <= size <= 129 for size in self.grid_hw
            )
            or type(self.iterations) is not int
            or not 1 <= self.iterations <= 20
            or not all(math.isfinite(value) and value > 0 for value in coefficients)
            or self.maximum_displacement > 0.5
        ):
            raise ValueError("Invalid straight-content fitting configuration")


def unit_lattice(height, width):
    vertical, horizontal = np.meshgrid(
        np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
    )
    return np.stack((horizontal, vertical), axis=-1)


def _bilinear_design(points, grid_hw):
    height, width = grid_hw
    x = np.clip(points[:, 0], 0, 1) * (width - 1)
    y = np.clip(points[:, 1], 0, 1) * (height - 1)
    column = np.minimum(x.astype(int), width - 2)
    row = np.minimum(y.astype(int), height - 2)
    dx = x - column
    dy = y - row
    indices = np.stack(
        (
            row * width + column,
            row * width + column + 1,
            (row + 1) * width + column,
            (row + 1) * width + column + 1,
        ),
        axis=1,
    )
    weights = np.stack(
        ((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy),
        axis=1,
    )
    rows = np.repeat(np.arange(len(points)), 4)
    return sparse.csr_matrix(
        (weights.ravel(), (rows, indices.ravel())),
        shape=(len(points), height * width),
    )


def _line_normal(points):
    center = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    return center, vectors[-1]


def minimum_cell_jacobian(grid):
    top = grid[:-1, 1:] - grid[:-1, :-1]
    bottom = grid[1:, 1:] - grid[1:, :-1]
    left = grid[1:, :-1] - grid[:-1, :-1]
    right = grid[1:, 1:] - grid[:-1, 1:]

    def determinant(horizontal, vertical):
        return (
            horizontal[..., 0] * vertical[..., 1]
            - horizontal[..., 1] * vertical[..., 0]
        )

    return min(
        determinant(top, left).min(),
        determinant(top, right).min(),
        determinant(bottom, left).min(),
        determinant(bottom, right).min(),
    )


def _curvature(traces, grid):
    residuals = []

    for trace in traces:
        transformed = _bilinear_design(trace.points, grid.shape[:2]) @ grid.reshape(
            -1, 2
        )
        center, normal = _line_normal(transformed)
        residuals.extend(((transformed - center) @ normal).tolist())

    return float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.0


def fit_straight_traces(traces, config=StraighteningConfig()):
    """Return a forward unit-square warp with the complete perimeter fixed.

    Each trace supplies a straightness constraint, with its direction estimated
    by total least squares. Alternating line estimation and regularized fitting
    leaves already straight, tilted structures unchanged. The solution retains
    the coarse mapping where traces provide insufficient geometric constraints.
    """
    traces = tuple(traces)

    if any(not isinstance(trace, StraightTrace) for trace in traces):
        raise ValueError("Straight-content fitting requires validated traces")

    height, width = config.grid_hw
    identity = unit_lattice(height, width)
    grid = identity.copy()
    interior = np.zeros((height, width), dtype=bool)
    interior[1:-1, 1:-1] = True
    indices = np.flatnonzero(interior.ravel())
    unknowns = len(indices)
    project = sparse.eye(height * width, format="csr")[:, indices]
    identity_matrix = sparse.eye(unknowns, format="csr")
    regularizers = [math.sqrt(config.ridge) * identity_matrix]

    # Second differences penalize bending while retaining affine behavior inside
    # supported regions. Perimeter nodes are excluded from the unknowns.
    for size, other, horizontal in ((width, height, True), (height, width, False)):
        difference = sparse.diags(
            (np.ones(size - 2), -2 * np.ones(size - 2), np.ones(size - 2)),
            (0, 1, 2),
            shape=(size - 2, size),
            format="csr",
        )
        operator = (
            sparse.kron(sparse.eye(other), difference)
            if horizontal
            else sparse.kron(difference, sparse.eye(other))
        )
        regularizers.append(math.sqrt(config.smoothness) * operator @ project)

    regularizer = sparse.vstack(regularizers, format="csr")
    regularizer = sparse.block_diag((regularizer, regularizer), format="csr")
    designs = [_bilinear_design(trace.points, config.grid_hw) for trace in traces]
    accepted_fraction = 0.0
    solver_converged = True

    for _ in range(config.iterations if traces else 0):
        rows = []
        targets = []

        for trace, design in zip(traces, designs, strict=True):
            transformed = design @ grid.reshape(-1, 2)
            center, normal = _line_normal(transformed)
            distances = (transformed - center) @ normal
            robust = 1 / np.sqrt(1 + (distances / config.robust_scale) ** 2)
            weights = np.sqrt(trace.confidence * robust / len(trace.points))
            restricted = design @ project
            constraint = sparse.hstack(
                (normal[0] * restricted, normal[1] * restricted), format="csr"
            )
            rows.append(sparse.diags(weights) @ constraint)
            targets.append(weights * ((center - trace.points) @ normal))

        system = sparse.vstack((*rows, regularizer), format="csr")
        target = np.concatenate((*targets, np.zeros(regularizer.shape[0])))
        solution = lsmr(system, target, atol=1e-9, btol=1e-9, maxiter=2000)
        solver_converged = solver_converged and solution[1] in {0, 1, 2, 4, 5}
        displacement = np.zeros((height * width, 2))
        displacement[indices] = solution[0].reshape(2, unknowns).T
        displacement = displacement.reshape(height, width, 2)
        maximum = np.linalg.norm(displacement, axis=-1).max()
        fraction = min(1.0, config.maximum_displacement / max(maximum, 1e-12))

        # All four cell-corner determinants are checked. A fixed, simple border
        # and positive local orientation protect the complete page domain.
        for _ in range(20):
            proposed = identity + fraction * displacement

            if minimum_cell_jacobian(proposed) > 1e-6 / ((height - 1) * (width - 1)):
                grid = proposed
                accepted_fraction = fraction
                break

            fraction *= 0.5
        else:
            raise RuntimeError("Straight-content fitting could not preserve topology")

    return grid, {
        "traces": len(traces),
        "points": sum(len(trace.points) for trace in traces),
        "initial_straightness_rms": _curvature(traces, identity),
        "fitted_straightness_rms": _curvature(traces, grid),
        "accepted_displacement_fraction": accepted_fraction,
        "minimum_cell_jacobian": float(minimum_cell_jacobian(grid)),
        "solver_converged": solver_converged,
        "scope": "straightness-only correction; absolute metric geometry is underdetermined",
    }


def invert_forward_grid(grid, output_hw, *, tolerance=1e-8, maximum_iterations=40):
    """Invert a bilinear forward map using damped Newton updates."""
    grid = np.asarray(grid, dtype=np.float64)

    if (
        grid.ndim != 3
        or grid.shape[-1] != 2
        or min(grid.shape[:2]) < 3
        or not np.isfinite(grid).all()
        or not np.isfinite(tolerance)
        or tolerance <= 0
        or type(maximum_iterations) is not int
        or maximum_iterations < 1
        or len(output_hw) != 2
        or any(type(size) is not int or size < 2 for size in output_hw)
        or minimum_cell_jacobian(grid) <= 0
    ):
        raise ValueError("A finite, orientation-preserving grid is required")

    height, width = grid.shape[:2]
    target = unit_lattice(*output_hw).reshape(-1, 2)
    points = target.copy()

    for _ in range(maximum_iterations):
        x = np.clip(points[:, 0], 0, 1) * (width - 1)
        y = np.clip(points[:, 1], 0, 1) * (height - 1)
        column = np.minimum(x.astype(int), width - 2)
        row = np.minimum(y.astype(int), height - 2)
        dx = (x - column)[:, None]
        dy = (y - row)[:, None]
        top_left = grid[row, column]
        horizontal = grid[row, column + 1] - top_left
        vertical = grid[row + 1, column] - top_left
        cross = grid[row + 1, column + 1] - top_left - horizontal - vertical
        mapped = top_left + horizontal * dx + vertical * dy + cross * dx * dy
        residual = mapped - target

        if np.linalg.norm(residual, axis=1).max() < tolerance:
            return points.reshape(*output_hw, 2)

        derivative_x = (horizontal + cross * dy) * (width - 1)
        derivative_y = (vertical + cross * dx) * (height - 1)
        determinant = (
            derivative_x[:, 0] * derivative_y[:, 1]
            - derivative_x[:, 1] * derivative_y[:, 0]
        )
        update = (
            np.stack(
                (
                    (
                        derivative_y[:, 1] * residual[:, 0]
                        - derivative_y[:, 0] * residual[:, 1]
                    ),
                    (
                        -derivative_x[:, 1] * residual[:, 0]
                        + derivative_x[:, 0] * residual[:, 1]
                    ),
                ),
                axis=1,
            )
            / determinant[:, None]
        )
        update /= np.maximum(1, np.linalg.norm(update, axis=1, keepdims=True) / 0.1)
        points = np.clip(points - update, 0, 1)

    raise RuntimeError("Straight-content warp inversion did not converge")


def trace_tangent_field(
    double_angle,
    confidence,
    foreground,
    *,
    minimum_confidence=0.35,
    maximum_traces=96,
    step_pixels=1.5,
    minimum_length_pixels=24,
):
    """Trace unoriented predicted directions; confidence gates unsupported parts.

    Angles use the field's pixel frame. Double-angle encoding identifies opposite
    tangent signs, and tracing chooses the sign consistent with its previous step.
    """
    double_angle = np.asarray(double_angle, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    foreground = np.asarray(foreground)

    if (
        confidence.ndim != 2
        or min(confidence.shape) < 3
        or double_angle.shape != (2, *confidence.shape)
        or foreground.shape != confidence.shape
        or not np.isfinite(confidence).all()
        or not np.isfinite(double_angle).all()
        or np.any((confidence < 0) | (confidence > 1))
        or not 0 < minimum_confidence <= 1
        or type(maximum_traces) is not int
        or not 1 <= maximum_traces <= 512
        or not math.isfinite(step_pixels)
        or step_pixels <= 0
        or not math.isfinite(minimum_length_pixels)
        or minimum_length_pixels <= 0
    ):
        raise ValueError("Invalid straight-content tangent fields")

    height, width = confidence.shape
    support = foreground.astype(bool)
    available = confidence * support
    traces = []
    scale = np.array([width - 1, height - 1], dtype=np.float64)
    y, x = np.ogrid[:height, :width]

    def sample(point):
        location = np.array([[point[1]], [point[0]]])
        evidence = map_coordinates(confidence, location, order=1, mode="constant")[0]
        direction = np.array(
            [
                map_coordinates(channel, location, order=1, mode="constant")[0]
                for channel in double_angle
            ]
        )
        angle = 0.5 * math.atan2(direction[1], direction[0])
        tangent = np.array([math.cos(angle), math.sin(angle)])
        return evidence, tangent, np.linalg.norm(direction)

    for _ in range(maximum_traces):
        row, column = np.unravel_index(np.argmax(available), available.shape)

        if available[row, column] < minimum_confidence:
            break

        seed = np.array([column, row], dtype=np.float64)
        evidence, initial, coherence = sample(seed)
        pieces = []
        scores = [evidence]

        for sign in (-1, 1):
            points = []
            point = seed.copy()
            previous = initial * sign

            for _ in range(2 * (height + width)):
                evidence, tangent, coherence = sample(point)
                tangent *= 1 if np.dot(tangent, previous) >= 0 else -1

                if (
                    evidence < minimum_confidence
                    or coherence < 0.25
                    or np.dot(tangent, previous) < math.cos(math.pi / 6)
                ):
                    break

                next_point = point + step_pixels * tangent

                if np.any(next_point < 0) or np.any(next_point > scale):
                    break

                pixel = np.rint(next_point).astype(int)

                if not support[pixel[1], pixel[0]]:
                    break

                if points and np.linalg.norm(next_point - seed) < step_pixels:
                    break

                points.append(next_point)
                scores.append(evidence)
                point = next_point
                previous = tangent

            pieces.append(points)

        points = np.array([*reversed(pieces[0]), seed, *pieces[1]])

        for point in points:
            available[(x - point[0]) ** 2 + (y - point[1]) ** 2 <= 16] = 0

        if (
            len(points) >= 5
            and (len(points) - 1) * step_pixels >= minimum_length_pixels
        ):
            traces.append(StraightTrace(points / scale, float(np.mean(scores))))

    return traces
