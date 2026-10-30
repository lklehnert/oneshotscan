"""Perspective camera diagnostics and classical surface-normal integration."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import rq
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class FittedCamera:
    intrinsics: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    projection: np.ndarray
    reprojection_errors: np.ndarray
    positive_depth_fraction: float
    world_thickness_ratio: float


def _points(values, dimensions, name):
    values = np.asarray(values, dtype=np.float64)

    if (
        values.ndim != 2
        or values.shape[1] != dimensions
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{name} requires finite N by {dimensions} points")

    return values


def _normalization(points):
    center = points.mean(axis=0)
    distance = np.sqrt(np.mean(np.sum((points - center) ** 2, axis=-1)))

    if distance <= np.finfo(float).eps:
        raise ValueError("Camera correspondences have zero spatial extent")

    scale = np.sqrt(points.shape[1]) / distance
    transform = np.eye(points.shape[1] + 1)
    transform[:-1, :-1] *= scale
    transform[:-1, -1] = -center * scale
    homogeneous = np.column_stack((points, np.ones(len(points))))
    return homogeneous @ transform.T, transform


def fit_label_camera(xyz, xy, *, max_fit_points=1024):
    """Fit XYZ/XY supervision with normalized DLT; never an RGB inference API.

    Planar labels cannot identify a general perspective camera and are rejected.
    All supplied points contribute to the returned reprojection diagnostics.
    """
    xyz = _points(xyz, 3, "World coordinates")
    xy = _points(xy, 2, "Image coordinates")

    if len(xyz) != len(xy) or len(xyz) < 12 or max_fit_points < 12:
        raise ValueError("Camera fitting requires at least twelve matched points")

    singular = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
    thickness = float(singular[-1] / singular[0])

    if thickness < 1e-5:
        raise ValueError("Planar XYZ cannot identify a perspective camera")

    indices = np.linspace(0, len(xyz) - 1, min(max_fit_points, len(xyz))).astype(int)
    world, world_transform = _normalization(xyz[indices])
    image, image_transform = _normalization(xy[indices])
    zero = np.zeros_like(world)
    design = np.empty((2 * len(indices), 12))
    design[::2] = np.concatenate((world, zero, -image[:, :1] * world), axis=1)
    design[1::2] = np.concatenate((zero, world, -image[:, 1:2] * world), axis=1)
    _, _, vectors = np.linalg.svd(design, full_matrices=False)
    projection = np.linalg.solve(
        image_transform, vectors[-1].reshape(3, 4) @ world_transform
    )

    if np.linalg.det(projection[:, :3]) < 0:
        projection *= -1

    intrinsics, rotation = rq(projection[:, :3])
    signs = np.diag(np.where(np.diag(intrinsics) < 0, -1.0, 1.0))
    intrinsics = intrinsics @ signs
    rotation = signs @ rotation
    translation = np.linalg.solve(intrinsics, projection[:, 3])
    scale = intrinsics[2, 2]
    intrinsics = intrinsics / scale
    projection = projection / scale
    camera_points = xyz @ rotation.T + translation
    projected = np.column_stack((xyz, np.ones(len(xyz)))) @ projection.T

    if np.any(np.abs(projected[:, 2]) < 1e-12):
        raise ValueError("Fitted camera projects labels onto its focal plane")

    errors = np.linalg.norm(projected[:, :2] / projected[:, 2:] - xy, axis=-1)
    return FittedCamera(
        intrinsics,
        rotation,
        translation,
        projection,
        errors,
        float((camera_points[:, 2] > 0).mean()),
        thickness,
    )


def surface_normals(xyz):
    """Return finite-difference unit normals on a complete structured surface."""
    xyz = np.asarray(xyz, dtype=np.float64)

    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or min(xyz.shape[:2]) < 3
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Normals require a finite H by W by 3 surface")

    tangent_v, tangent_u = np.gradient(xyz, axis=(0, 1), edge_order=2)
    normals = np.cross(tangent_u, tangent_v)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)

    if (lengths < 1e-12).any():
        raise ValueError("Degenerate surface has no unique normal")

    return normals / lengths


def camera_rays(xy, intrinsics):
    xy = _points(xy, 2, "Image coordinates")
    intrinsics = np.asarray(intrinsics, dtype=np.float64)

    if (
        intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
        or abs(np.linalg.det(intrinsics)) < 1e-12
    ):
        raise ValueError("Camera rays require invertible finite intrinsics")

    rays = np.linalg.solve(intrinsics, np.column_stack((xy, np.ones(len(xy)))).T).T

    if np.any(np.abs(rays[:, 2]) < 1e-12):
        raise ValueError("Camera rays cannot lie in the image plane")

    return rays / rays[:, 2:]


def grid_edges(shape):
    if len(shape) != 2 or min(shape) < 2:
        raise ValueError("Surface graph requires at least a two by two grid")

    nodes = np.arange(np.prod(shape)).reshape(shape)
    horizontal = np.column_stack((nodes[:, :-1].ravel(), nodes[:, 1:].ravel()))
    vertical = np.column_stack((nodes[:-1].ravel(), nodes[1:].ravel()))
    return np.concatenate((horizontal, vertical))


def integrate_normals(xy, normals, edges, intrinsics, *, grazing_cosine=1e-5):
    """Recover relative positive depth from neighboring tangent-plane constraints.

    Mid-ray planes give exact depth ratios for planar patches. Log-depth is
    solved on the supplied graph with one gauge, then centered to unit geometric
    mean depth. No annotation, page-coordinate map or material extent is used.
    """
    xy = _points(xy, 2, "Image coordinates")
    normals = _points(normals, 3, "Surface normals")
    edges = np.asarray(edges)

    if (
        len(normals) != len(xy)
        or len(xy) < 3
        or edges.ndim != 2
        or edges.shape[1] != 2
        or not np.issubdtype(edges.dtype, np.integer)
        or len(edges) < 2
        or (edges < 0).any()
        or (edges >= len(xy)).any()
        or (edges[:, 0] == edges[:, 1]).any()
        or not 0 < grazing_cosine < 1
    ):
        raise ValueError("Normal integration requires a valid matched surface graph")

    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)

    if (lengths < 1e-12).any():
        raise ValueError("Zero normals cannot constrain depth")

    normals = normals / lengths
    rays = camera_rays(xy, intrinsics)
    left, right = edges.T
    middle = (rays[left] + rays[right]) / 2
    dots = np.column_stack(
        (
            np.sum(normals[left] * rays[left], axis=-1),
            np.sum(normals[left] * middle, axis=-1),
            np.sum(normals[right] * middle, axis=-1),
            np.sum(normals[right] * rays[right], axis=-1),
        )
    )
    ray_lengths = np.column_stack(
        (
            np.linalg.norm(rays[left], axis=-1),
            np.linalg.norm(middle, axis=-1),
            np.linalg.norm(middle, axis=-1),
            np.linalg.norm(rays[right], axis=-1),
        )
    )
    cosine = np.abs(dots) / ray_lengths
    usable = (cosine.min(axis=1) > grazing_cosine) & (
        (dots[:, 0] * dots[:, 1] > 0) & (dots[:, 2] * dots[:, 3] > 0)
    )
    left, right = left[usable], right[usable]
    dots = dots[usable]
    values = np.log(np.abs(dots[:, 0] / dots[:, 1])) + np.log(
        np.abs(dots[:, 2] / dots[:, 3])
    )
    incidence = sparse.coo_matrix(
        (
            np.tile([-1.0, 1.0], len(left)),
            (
                np.repeat(np.arange(len(left)), 2),
                np.column_stack((left, right)).ravel(),
            ),
        ),
        shape=(len(left), len(xy)),
    ).tocsr()
    laplacian = (incidence.T @ incidence).tocsr()
    components = connected_components(laplacian, directed=False, return_labels=False)

    if components != 1:
        raise ValueError(
            "Usable normal constraints do not connect the complete surface"
        )

    reduced = incidence[:, 1:]
    log_depth = np.zeros(len(xy))
    log_depth[1:] = spsolve(reduced.T @ reduced, reduced.T @ values)
    log_depth -= log_depth.mean()

    if not np.isfinite(log_depth).all() or np.max(np.abs(log_depth)) > 20:
        raise ValueError("Integrated normal constraints have unstable relative depth")

    residual = incidence @ log_depth - values
    diagnostics = {
        "candidate_edges": len(edges),
        "usable_edges": len(left),
        "unsupported_edge_fraction": float(1 - usable.mean()),
        "log_depth_edge_rms": float(np.sqrt(np.mean(residual**2))),
        "relative_depth_range": [
            float(np.exp(log_depth.min())),
            float(np.exp(log_depth.max())),
        ],
        "gauge": "unit geometric mean depth",
    }
    return rays * np.exp(log_depth[:, None]), diagnostics
