"""Training targets and projection for a camera-coupled 3D paper model.

Camera fitting consumes annotations only to test the representation and construct
training targets. A scanner must infer its camera and sheet from RGB instead.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SheetFrame:
    points: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    width: float


def canonical_sheet(xyz):
    """Remove the annotation's rigid frame and fix mean material width to one."""
    xyz = np.asarray(xyz, dtype=np.float64)

    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or min(xyz.shape[:2]) < 2
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("A complete finite material grid of 3D points is required")

    across = np.diff(xyz, axis=1)
    down = np.diff(xyz, axis=0)
    width = float(np.linalg.norm(across, axis=-1).sum(axis=1).mean())
    horizontal = across.mean(axis=(0, 1))
    vertical = down.mean(axis=(0, 1))
    horizontal_norm = float(np.linalg.norm(horizontal))

    if width <= 1e-12 or horizontal_norm <= width * 1e-10:
        raise ValueError("The sheet has a degenerate horizontal material axis")

    horizontal = horizontal / horizontal_norm
    vertical = vertical - horizontal * np.dot(vertical, horizontal)
    vertical_norm = float(np.linalg.norm(vertical))

    if vertical_norm <= width * 1e-10:
        raise ValueError("The sheet has a degenerate vertical material axis")

    vertical = vertical / vertical_norm
    normal = np.cross(horizontal, vertical)
    axes = np.column_stack((horizontal, vertical, normal))
    origin = xyz.mean(axis=(0, 1))
    points = (xyz - origin) @ axes / width
    return SheetFrame(points, origin, axes, width)


def image_coordinates(xy, image_hw):
    xy = np.asarray(xy, dtype=np.float64)
    image_hw = np.asarray(image_hw, dtype=np.float64)

    if (
        xy.shape[-1] != 2
        or image_hw.shape != (2,)
        or not np.isfinite(xy).all()
        or not np.isfinite(image_hw).all()
        or (image_hw <= 1).any()
    ):
        raise ValueError(
            "Finite pixel coordinates and a valid source frame are required"
        )

    return (xy + 0.5) * 2 / image_hw[::-1] - 1


def project_sheet(points, camera, image_hw):
    """Project every node; report unsupported depths without dropping any point."""
    points = np.asarray(points, dtype=np.float64)
    camera = np.asarray(camera, dtype=np.float64)
    image_hw = np.asarray(image_hw, dtype=np.float64)

    if (
        points.ndim < 2
        or points.shape[-1] != 3
        or camera.shape != (3, 4)
        or image_hw.shape != (2,)
        or not np.isfinite(points).all()
        or not np.isfinite(camera).all()
        or not np.isfinite(image_hw).all()
        or (image_hw <= 1).any()
    ):
        raise ValueError("A finite 3D sheet, 3x4 camera and source frame are required")

    homogeneous = points @ camera[:, :3].T + camera[:, 3]
    depth = homogeneous[..., 2]
    supported = depth > 1e-8
    denominator = np.where(supported, depth, 1.0)
    normalized = homogeneous[..., :2] / denominator[..., None]
    xy = (normalized + 1) * image_hw[::-1] / 2 - 0.5
    return xy, supported, depth


def _affine_initialization(points, targets):
    design = np.column_stack((points, np.ones(len(points))))
    affine, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
    camera = np.zeros((3, 4))
    camera[:2] = affine.T
    camera[2, 3] = 1.0
    return camera


def _projective_initialization(points, targets):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    zeros = np.zeros_like(homogeneous)
    first = np.column_stack((homogeneous, zeros, -targets[:, :1] * homogeneous))
    second = np.column_stack((zeros, homogeneous, -targets[:, 1:] * homogeneous))
    design = np.concatenate((first, second), axis=0)
    _, singular, right = np.linalg.svd(design, full_matrices=False)

    if singular[-2] <= singular[0] * 1e-11:
        return None

    camera = right[-1].reshape(3, 4)

    if abs(camera[2, 3]) < 1e-10:
        return None

    return camera / camera[2, 3]


def fit_camera_annotations(xyz, xy, image_hw, *, maximum_evaluations=100):
    """Fit an uncalibrated central camera to labels, never for RGB inference.

    All twelve camera entries are allowed apart from the fixed projective scale.
    This relaxed camera includes more calibration freedom than the earlier
    single-focal-length physical model. It supplies an adequacy diagnostic, not
    a recovered physical calibration or a qualifying scanner prediction.
    """
    frame = canonical_sheet(xyz)
    xy = np.asarray(xy, dtype=np.float64)

    if xy.shape != (*frame.points.shape[:2], 2):
        raise ValueError("The complete 2D and 3D material grids must correspond")

    if type(maximum_evaluations) is not int or maximum_evaluations < 1:
        raise ValueError("A positive camera-fit evaluation limit is required")

    targets = image_coordinates(xy, image_hw).reshape(-1, 2)
    points = frame.points.reshape(-1, 3)
    image_scale = np.asarray(image_hw, dtype=np.float64)[::-1] / 2
    candidates = [_affine_initialization(points, targets)]
    projective = _projective_initialization(points, targets)

    if projective is not None:
        candidates.append(projective)

    def decode(parameters):
        camera = np.empty((3, 4))
        camera.reshape(-1)[:-1] = parameters
        camera[2, 3] = 1.0
        return camera

    def residual(parameters):
        camera = decode(parameters)
        homogeneous = points @ camera[:, :3].T + camera[:, 3]
        depth = homogeneous[:, 2]
        safe_depth = np.maximum(depth, 1e-5)
        projected = homogeneous[:, :2] / safe_depth[:, None]
        pixel_error = (projected - targets) * image_scale
        depth_penalty = np.minimum(depth - 1e-4, 0) * max(image_hw) * 100
        return np.concatenate((pixel_error.reshape(-1), depth_penalty))

    solutions = []

    for initial in candidates:
        fitted = least_squares(
            residual,
            initial.reshape(-1)[:-1],
            method="trf",
            loss="linear",
            x_scale="jac",
            max_nfev=maximum_evaluations,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        camera = decode(fitted.x)
        predicted, supported, depth = project_sheet(frame.points, camera, image_hw)
        errors = np.linalg.norm(predicted - xy, axis=-1)
        objective = float(np.dot(fitted.fun, fitted.fun))
        solutions.append(
            {
                "camera": camera,
                "predicted_xy": predicted,
                "supported": supported,
                "depth": depth,
                "errors": errors,
                "objective": objective,
                "converged": bool(fitted.success),
                "evaluations": int(fitted.nfev),
            }
        )

    solution = min(solutions, key=lambda item: item["objective"])
    return {**solution, "sheet": frame.points, "candidate_count": len(solutions)}
