"""Calibrated format stress cases built from permitted validation meshes."""

import cv2
import numpy as np
from scipy.optimize import brentq

from oneshotscan.aspect.training import material_dimensions
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.render import Mesh, rasterize, sample_texture


FORMAT_DIMENSIONS = {
    "DIN-A": (210.0, 297.0),
    "US-Letter": (8.5, 11.0),
    "US-Legal": (8.5, 14.0),
    "US-Tabloid": (11.0, 17.0),
}


def scale_material_ratio(mesh, requested):
    """Change physical X scale, solving for the actual 3D polyline ratio."""
    mesh = np.asarray(mesh, dtype=float)

    if (
        mesh.ndim != 3
        or mesh.shape[-1] != 3
        or min(mesh.shape[:2]) < 3
        or not np.isfinite(mesh).all()
        or not np.isfinite(requested)
        or requested <= 0
    ):
        raise ValueError("Format scaling needs a finite mesh and positive ratio")

    def ratio_at(log_scale):
        candidate = mesh * [np.exp(log_scale), 1, 1]
        width, height = material_dimensions(candidate)
        return width / max(height, 1e-12)

    lower, upper = -7.0, 7.0

    if (ratio_at(lower) - requested) * (ratio_at(upper) - requested) > 0:
        raise ValueError("The requested ratio is unreachable by physical X scaling")

    scale = np.exp(brentq(lambda value: ratio_at(value) - requested, lower, upper))
    result = mesh * [scale, 1, 1]
    width, height = material_dimensions(result)

    if not np.isclose(width / height, requested, rtol=1e-7):
        raise ValueError("Physical format scaling did not reach its declared ratio")

    return result, float(scale)


def observed_background(blank_rgb, visible):
    """Return a context patch whose pixels all lie outside the original paper."""
    blank_rgb = np.asarray(blank_rgb)
    visible = np.asarray(visible, dtype=bool)

    if blank_rgb.shape != (*visible.shape, 3) or visible.ndim != 2:
        raise ValueError("Background extraction needs registered RGB and a page mask")

    # Zero padding makes distance also respect the image boundary.
    exterior = np.pad((~visible).astype(np.uint8), 1)
    distance = cv2.distanceTransform(exterior, cv2.DIST_L2, 5)[1:-1, 1:-1]
    row, column = np.unravel_index(np.argmax(distance), distance.shape)
    radius = int(np.floor(distance[row, column] / np.sqrt(2))) - 1

    if radius < 1:
        raise ValueError("The source photo has insufficient observed background")

    region = np.s_[
        row - radius : row + radius + 1, column - radius : column + radius + 1
    ]

    if visible[region].any():
        raise ValueError("The background patch contains source paper")

    return blank_rgb[region].copy()


def render_format(mesh, texture, background, rotation, *, image_hw=(320, 320)):
    """Project a physical mesh and texture; no markers or 2D page stretching."""
    mesh = np.asarray(mesh, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    height, width = image_hw
    intrinsics = np.array(
        [
            [1.12 * width, 0, (width - 1) / 2],
            [0, 1.22 * height, (height - 1) / 2],
            [0, 0, 1],
        ],
        dtype=float,
    )
    camera_xyz = (mesh - mesh.mean(axis=(0, 1))) @ rotation.T
    span = np.ptp(camera_xyz, axis=(0, 1))
    depth = max(
        intrinsics[0, 0] * span[0] / (0.72 * width),
        intrinsics[1, 1] * span[1] / (0.72 * height),
    ) + np.max(np.abs(camera_xyz[..., 2]))
    camera = Camera(intrinsics, np.eye(3), np.array([0, 0, depth]), image_hw)
    spec = GridSpec(*mesh.shape[:2])
    surface = Mesh(camera_xyz.reshape(-1, 3), spec.uv(), spec.triangles())
    xy, z = camera.project(surface.xyz)

    if (
        np.any(z <= 0)
        or np.any(xy < 4)
        or np.any(xy[:, 0] >= width - 4)
        or np.any(xy[:, 1] >= height - 4)
    ):
        raise ValueError("The calibrated format camera truncates the page")

    raster = rasterize(surface, camera)
    image = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    image = np.asarray(image, dtype=np.float32).copy()
    material = sample_texture(texture, raster.uv)
    light = np.array([0.25, -0.35, 0.9])
    light /= np.linalg.norm(light)
    shading = 0.65 + 0.3 * np.abs(raster.normals @ light)
    paper = (0.75 * material + 0.25) * shading[..., None]
    image[raster.valid] = paper[raster.valid]
    return (
        np.clip(image, 0, 1),
        camera.intrinsics.copy(),
        xy.reshape(mesh.shape[:2] + (2,)),
        raster.valid,
    )
