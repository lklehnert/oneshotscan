"""Arc-length-preserving folded sheets fitted to photograph evidence."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class StructuralTrace:
    """Image points believed to share one horizontal paper coordinate."""

    xy: np.ndarray
    score: float
    kind: str = "text"

    def __post_init__(self):
        points = np.asarray(self.xy)

        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
            or not np.isfinite(self.score)
            or not 0 < self.score <= 1
        ):
            raise ValueError("Traces require finite points and a score in (0, 1]")


@dataclass(frozen=True)
class RibbonCamera:
    """A ruled sheet and an estimated square-pixel pinhole camera.

    Sheet width is the arbitrary 3D length unit. Each strip has unit material
    speed, so unfolding preserves lengths within this restricted surface family.
    Principal point is fixed at the photo center; focal length is estimated.
    """

    rotation: np.ndarray
    translation: np.ndarray
    focal: float
    height: float
    angles: np.ndarray
    image_hw: tuple[int, int]

    def surface(self, uv):
        coordinates = np.asarray(uv, dtype=np.float64)

        if (
            coordinates.shape[-1:] != (2,)
            or not np.isfinite(coordinates).all()
            or np.any((coordinates < 0) | (coordinates > 1))
        ):
            raise ValueError("Material coordinates must be finite and in [0, 1]")

        angles = np.asarray(self.angles, dtype=float)

        if (
            angles.ndim != 1
            or not len(angles)
            or not np.isfinite(angles).all()
            or not np.isfinite(self.height)
            or self.height <= 0
        ):
            raise ValueError("The ribbon needs finite strip angles and positive height")

        count = len(angles)
        widths = np.clip(
            coordinates[..., 0, None] - np.arange(count) / count,
            0,
            1 / count,
        )
        center_widths = np.clip(0.5 - np.arange(count) / count, 0, 1 / count)
        x = (widths - center_widths) @ np.cos(angles)
        z = (widths - center_widths) @ np.sin(angles)
        y = (coordinates[..., 1] - 0.5) * self.height
        return np.stack((x, y, z), axis=-1)

    def camera_points(self, uv):
        rotation, _ = cv2.Rodrigues(np.asarray(self.rotation, dtype=float))
        return self.surface(uv) @ rotation.T + np.asarray(self.translation)

    def project(self, uv):
        camera = self.camera_points(uv)
        depth = camera[..., 2]

        if np.any(depth <= 1e-6):
            raise ValueError("The visible sheet must stay in front of the camera")

        center = (np.asarray(self.image_hw[::-1], dtype=float) - 1) / 2
        return camera[..., :2] / depth[..., None] * self.focal + center

    def grid(self, output_hw):
        if len(output_hw) != 2 or any(
            not isinstance(size, (int, np.integer)) or size < 2 for size in output_hw
        ):
            raise ValueError("A map needs at least two samples on each axis")

        v, u = np.meshgrid(
            np.linspace(0, 1, output_hw[0]),
            np.linspace(0, 1, output_hw[1]),
            indexing="ij",
        )
        return self.project(np.stack((u, v), axis=-1))


@dataclass(frozen=True)
class RibbonFit:
    camera: RibbonCamera
    trace_levels: np.ndarray
    diagnostics: dict


def polyline_residual(points, curve):
    """Vector from the closest point on a piecewise-linear curve to each point."""
    points = np.asarray(points, dtype=float)
    curve = np.asarray(curve, dtype=float)

    if (
        points.ndim != 2
        or points.shape[1] != 2
        or curve.ndim != 2
        or curve.shape[1] != 2
        or len(curve) < 2
        or not np.isfinite(points).all()
        or not np.isfinite(curve).all()
    ):
        raise ValueError("Finite point arrays and a curve with two nodes are required")

    edges = np.diff(curve, axis=0)
    displacement = points[:, None] - curve[None, :-1]
    fractions = np.sum(displacement * edges, axis=-1) / np.maximum(
        np.sum(edges**2, axis=-1), 1e-20
    )
    closest = curve[None, :-1] + np.clip(fractions, 0, 1)[..., None] * edges
    residuals = points[:, None] - closest
    selected = np.argmin(np.sum(residuals**2, axis=-1), axis=1)
    return residuals[np.arange(len(points)), selected]


def _sample_points(points, maximum):
    points = np.asarray(points, dtype=float)
    indices = np.linspace(0, len(points) - 1, min(maximum, len(points))).round()
    return points[indices.astype(int)]


def _initial_camera(corners, image_hw, focal_factor, strips):
    upper = np.linalg.norm(corners[1] - corners[0])
    lower = np.linalg.norm(corners[2] - corners[3])
    left = np.linalg.norm(corners[3] - corners[0])
    right = np.linalg.norm(corners[2] - corners[1])
    height = float(np.clip((left + right) / max(upper + lower, 1), 0.22, 4.5))
    focal = max(image_hw) * focal_factor
    center = (np.asarray(image_hw[::-1], dtype=float) - 1) / 2
    intrinsic = np.array(
        [[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]], dtype=float
    )
    object_points = np.array(
        [
            [-0.5, -height / 2, 0],
            [0.5, -height / 2, 0],
            [0.5, height / 2, 0],
            [-0.5, height / 2, 0],
        ]
    )
    success, rotation, translation = cv2.solvePnP(
        object_points, corners, intrinsic, None, flags=cv2.SOLVEPNP_IPPE
    )

    if not success or translation[2, 0] <= 0:
        raise ValueError("Could not initialize a positive-depth sheet pose")

    return RibbonCamera(
        rotation.ravel(),
        translation.ravel(),
        focal,
        height,
        np.zeros(strips),
        tuple(image_hw),
    )


def _encode(camera, levels):
    return np.concatenate(
        [
            camera.rotation,
            camera.translation[:2],
            [np.log(camera.translation[2])],
            [np.log(camera.focal / max(camera.image_hw))],
            [np.log(camera.height)],
            camera.angles[1:],
            levels,
        ]
    )


def _decode(parameters, image_hw, strips):
    camera = RibbonCamera(
        parameters[:3],
        np.array([*parameters[3:5], np.exp(parameters[5])]),
        np.exp(parameters[6]) * max(image_hw),
        np.exp(parameters[7]),
        np.concatenate(([0.0], parameters[8 : 7 + strips])),
        tuple(image_hw),
    )
    return camera, parameters[7 + strips :]


def _paper_sides(camera):
    along = np.linspace(0, 1, len(camera.angles) + 1)
    return [
        camera.project(np.column_stack((along, np.zeros_like(along)))),
        camera.project(np.array([[1, 0], [1, 1]])),
        camera.project(np.column_stack((along, np.ones_like(along)))),
        camera.project(np.array([[0, 0], [0, 1]])),
    ]


def fit_ribbon(
    corners,
    sides,
    traces,
    image_hw,
    *,
    strips=16,
    max_nfev=180,
    focal_seeds=(0.7, 1.4, 2.8),
):
    """Fit only image-derived observations; no geometry labels enter this API.

    Sides run top, right, bottom, left. Text traces may curve or kink in image
    space. Their latent paper heights are fitted jointly with the sheet and
    camera. Four complete side contours constrain the full-page extent.
    """
    corners = np.asarray(corners, dtype=float)

    if (
        corners.shape != (4, 2)
        or not np.isfinite(corners).all()
        or len(sides) != 4
        or any(np.asarray(side).shape[0] < 2 for side in sides)
        or len(image_hw) != 2
        or min(image_hw) < 16
        or not isinstance(strips, int)
        or not 2 <= strips <= 128
        or not isinstance(max_nfev, int)
        or max_nfev < 1
        or not focal_seeds
        or any(not np.isfinite(seed) or not 0.3 <= seed <= 8 for seed in focal_seeds)
    ):
        raise ValueError("Invalid full-page ribbon-fitting inputs")

    side_points = [_sample_points(side, 48) for side in sides]
    ranked_traces = sorted(traces, key=lambda trace: -trace.score)[:24]
    trace_points = [_sample_points(trace.xy, 32) for trace in ranked_traces]
    corner_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    inverse = cv2.getPerspectiveTransform(
        corners.astype(np.float32), corner_uv.astype(np.float32)
    )
    levels = []

    for points in trace_points:
        material = cv2.perspectiveTransform(points[None], inverse)[0]
        levels.append(float(np.clip(np.median(material[:, 1]), 0.01, 0.99)))

    levels = np.asarray(levels)
    active = np.ones(len(ranked_traces), dtype=bool)
    u = np.linspace(0, 1, strips + 1)
    node_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    lower = np.r_[
        np.full(3, -np.pi),
        [-10, -10, -2.3, -1.4, -1.6],
        np.full(strips - 1, -1.4),
        np.full(len(levels), 0.001),
    ]
    upper = np.r_[
        np.full(3, np.pi),
        [10, 10, 3.4, 2.3, 1.6],
        np.full(strips - 1, 1.4),
        np.full(len(levels), 0.999),
    ]
    residual_count = 8 + sum(2 * len(side) for side in side_points)
    residual_count += sum(2 * len(points) for points in trace_points)
    residual_count += strips - 1 + 1
    outcomes = []

    def residual(parameters):
        camera, current_levels = _decode(parameters, image_hw, strips)

        if np.any(camera.camera_points(node_uv)[..., 2] <= 0.02):
            return np.full(residual_count, max(image_hw) * 10.0)

        try:
            projected_sides = _paper_sides(camera)
            pieces = [(camera.project(corner_uv) - corners).ravel() * 2]

            for points, curve in zip(side_points, projected_sides, strict=True):
                pieces.append(polyline_residual(points, curve).ravel())

            for index, (trace, points) in enumerate(
                zip(ranked_traces, trace_points, strict=True)
            ):
                curve = camera.project(
                    np.column_stack((u, np.full_like(u, current_levels[index])))
                )
                weight = np.sqrt(trace.score) if active[index] else 0.0
                pieces.append(polyline_residual(points, curve).ravel() * weight)

            # Small priors stabilize weakly observed focal/shape combinations.
            pieces.append(np.diff(camera.angles) * 0.5)
            pieces.append(np.array([(parameters[6] - focal_prior) * 0.25]))
            return np.concatenate(pieces)
        except ValueError:
            return np.full(residual_count, max(image_hw) * 10.0)

    for seed in focal_seeds:
        initial = _initial_camera(corners, image_hw, seed, strips)
        parameters = np.clip(_encode(initial, levels), lower + 1e-6, upper - 1e-6)
        focal_prior = float(np.log(seed))
        fitted = least_squares(
            residual,
            parameters,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=2.5,
            x_scale="jac",
            max_nfev=max_nfev,
        )
        outcomes.append((fitted, focal_prior))

    fitted, focal_prior = min(outcomes, key=lambda outcome: outcome[0].cost)
    camera, current_levels = _decode(fitted.x, image_hw, strips)
    trace_errors = []

    for points, level in zip(trace_points, current_levels, strict=True):
        curve = camera.project(np.column_stack((u, np.full_like(u, level))))
        trace_errors.append(
            float(np.median(np.linalg.norm(polyline_residual(points, curve), axis=-1)))
        )

    if len(trace_errors) >= 4:
        cutoff = max(3.0, 3 * float(np.median(trace_errors)))
        active = np.asarray(trace_errors) <= cutoff

        if not active.all():
            fitted = least_squares(
                residual,
                fitted.x,
                bounds=(lower, upper),
                loss="soft_l1",
                f_scale=2.5,
                x_scale="jac",
                max_nfev=max_nfev,
            )
            camera, current_levels = _decode(fitted.x, image_hw, strips)

    side_errors = []

    for points, curve in zip(side_points, _paper_sides(camera), strict=True):
        side_errors.extend(np.linalg.norm(polyline_residual(points, curve), axis=-1))

    return RibbonFit(
        camera,
        current_levels,
        {
            "surface_family": "parallel-fold ruled sheet with exact strip arc length",
            "strips": strips,
            "focal_length_source_px": float(camera.focal),
            "principal_point_assumption": "photo center; square pixels; zero distortion",
            "focal_seed_count": len(outcomes),
            "trace_count": len(ranked_traces),
            "trace_inliers": int(active.sum()),
            "initial_fit_trace_median_px": trace_errors,
            "boundary_median_px": float(np.median(side_errors)),
            "boundary_p95_px": float(np.quantile(side_errors, 0.95)),
            "robust_cost": float(fitted.cost),
            "solver_success": bool(fitted.success),
            "solver_nfev_final": int(fitted.nfev),
            "uses_learned_weights": False,
        },
    )
