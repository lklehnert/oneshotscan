"""Reproducible isometric strip meshes and material/projector marker images."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.render import Mesh, intersect_mesh, rasterize, sample_texture


@dataclass(frozen=True)
class SyntheticSample:
    image: NDArray
    source_rgb: NDArray
    unshaded_rgb: NDArray
    texture: NDArray
    xy: NDArray
    visible: NDArray
    material_uv: NDArray
    node_xyz: NDArray
    crease_horizontal: NDArray
    crease_vertical: NDArray
    camera: Camera
    projector: Camera | None
    projector_xy: NDArray | None
    metadata: dict


def strip_mesh(
    seed: int,
    resolution: GridSpec = GridSpec(33, 25),
    *,
    width_m: float = 0.210,
    height_m: float = 0.297,
    folded: bool = True,
) -> tuple[Mesh, dict]:
    """Integrate unit tangents, preserving every edge's intrinsic strip length."""
    rng = np.random.default_rng(seed)
    axis = int(rng.integers(0, 2))
    extent = width_m if axis == 0 else height_m
    count = resolution.cols if axis == 0 else resolution.rows
    coordinate = np.linspace(0.0, 1.0, count)
    midpoint = 0.5 * (coordinate[:-1] + coordinate[1:])
    amplitude = rng.uniform(-0.55, 0.55)
    phase = rng.uniform(-0.5, 0.5)
    crease = float(rng.choice([0.25, 0.5, 0.75]))
    fold_angle = rng.uniform(-0.9, 0.9) if folded else 0.0
    angle = amplitude * np.sin(2.0 * np.pi * (midpoint + phase))
    angle = angle + fold_angle * (midpoint >= crease)
    segment_length = extent / (count - 1)
    planar = np.r_[0.0, np.cumsum(np.cos(angle) * segment_length)]
    elevation = np.r_[0.0, np.cumsum(np.sin(angle) * segment_length)]
    planar = planar - 0.5 * (planar[0] + planar[-1])
    elevation = elevation - np.mean(elevation)
    uv = resolution.uv().reshape(resolution.rows, resolution.cols, 2)
    xyz = np.zeros((resolution.rows, resolution.cols, 3))

    if axis == 0:
        xyz[..., 0] = planar[None, :]
        xyz[..., 1] = (uv[..., 1] - 0.5) * height_m
        xyz[..., 2] = elevation[None, :]
    else:
        xyz[..., 0] = (uv[..., 0] - 0.5) * width_m
        xyz[..., 1] = planar[:, None]
        xyz[..., 2] = elevation[:, None]

    metadata = {
        "shape_family": "developable_strip",
        "axis": axis,
        "crease": crease,
        "fold_angle_rad": float(fold_angle),
        "width_m": width_m,
        "height_m": height_m,
        "mesh_rows": resolution.rows,
        "mesh_cols": resolution.cols,
    }
    return Mesh(xyz.reshape(-1, 3), uv.reshape(-1, 2), resolution.triangles()), metadata


def document_texture(seed: int, image_hw: tuple[int, int] = (768, 544)) -> NDArray:
    rng = np.random.default_rng(seed)
    height, width = image_hw
    texture = np.ones((height, width, 3), dtype=np.float32)
    texture *= rng.uniform(0.9, 1.0, size=(1, 1, 3)).astype(np.float32)
    ink = tuple(float(value) for value in rng.uniform(0.04, 0.18, size=3))
    cv2.putText(
        texture,
        "GEOMETRY SAMPLE",
        (24, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        ink,
        2,
        cv2.LINE_AA,
    )

    for line_number, y in enumerate(range(90, height - 35, 27)):
        text = f"{line_number + 1:02d}  Sample {seed:05d}: paper geometry and pixel sampling."
        cv2.putText(
            texture,
            text,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            ink,
            1,
            cv2.LINE_AA,
        )

    grain = rng.normal(0.0, 0.002, size=(height, width, 1))
    return np.clip(texture + grain, 0.0, 1.0).astype(np.float32)


def surface_nodes(mesh: Mesh, mesh_spec: GridSpec, uv: NDArray) -> NDArray:
    xyz = mesh.xyz.reshape(mesh_spec.rows, mesh_spec.cols, 3)
    column = uv[:, 0] * (mesh_spec.cols - 1)
    row = uv[:, 1] * (mesh_spec.rows - 1)
    left = np.minimum(np.floor(column).astype(int), mesh_spec.cols - 2)
    top = np.minimum(np.floor(row).astype(int), mesh_spec.rows - 2)
    horizontal = (column - left)[:, None]
    vertical = (row - top)[:, None]
    return (
        (1.0 - vertical) * (1.0 - horizontal) * xyz[top, left]
        + (1.0 - vertical) * horizontal * xyz[top, left + 1]
        + vertical * (1.0 - horizontal) * xyz[top + 1, left]
        + vertical * horizontal * xyz[top + 1, left + 1]
    )


def _material_pattern(uv: NDArray, spec: GridSpec, radius: float) -> NDArray:
    lattice = uv * np.array([spec.cols - 1, spec.rows - 1])
    difference = lattice - np.rint(lattice)
    mask = np.sum(difference**2, axis=-1) < radius**2

    # Inward satellites identify the four corners in this synthetic codebook.
    corners = [
        (0, 0, 1, 1),
        (spec.cols - 1, 0, -1, 1),
        (spec.cols - 1, spec.rows - 1, -1, -1),
        (0, spec.rows - 1, 1, -1),
    ]

    for code, (column, row, direction_x, direction_y) in enumerate(corners, 1):
        for satellite in range(code):
            center = np.array(
                [
                    column + direction_x * (0.23 + 0.15 * (satellite % 2)),
                    row + direction_y * (0.23 + 0.15 * (satellite // 2)),
                ]
            )
            mask |= np.sum((lattice - center) ** 2, axis=-1) < (radius * 0.7) ** 2

    within_pattern = (
        (lattice[..., 0] >= -radius)
        & (lattice[..., 0] <= spec.cols - 1 + radius)
        & (lattice[..., 1] >= -radius)
        & (lattice[..., 1] <= spec.rows - 1 + radius)
    )
    return mask & within_pattern


def _visibility(mesh: Mesh, camera: Camera, xyz: NDArray) -> tuple[NDArray, NDArray]:
    xy, depth = camera.project(xyz)
    origin, rays = camera.rays(xy)
    nearest, _, _ = intersect_mesh(mesh, origin, rays)
    height, width = camera.image_hw
    visible = (
        np.isfinite(xyz).all(axis=-1)
        & np.isfinite(xy).all(axis=-1)
        & (depth > 0.0)
        & (xy[:, 0] >= 0.0)
        & (xy[:, 0] <= width - 1)
        & (xy[:, 1] >= 0.0)
        & (xy[:, 1] <= height - 1)
        & (np.linalg.norm(nearest - xyz, axis=-1) < 1e-5)
    )
    return xy, visible


def generate_sample(
    seed: int,
    spec: GridSpec = GridSpec(),
    *,
    shape_seed: int | None = None,
    image_hw: tuple[int, int] = (512, 512),
    mode: str = "material",
    occlusion_probability: float = 0.35,
) -> SyntheticSample:
    if mode not in {"material", "projected"}:
        raise ValueError("Marker mode must be material or projected")

    if min(image_hw) < 32 or not 0.0 <= occlusion_probability <= 1.0:
        raise ValueError("Invalid synthesis dimensions or occlusion probability")

    shape_seed = seed if shape_seed is None else shape_seed
    rng = np.random.default_rng(seed)
    mesh_spec = GridSpec(33, 25)
    mesh, shape_metadata = strip_mesh(shape_seed, mesh_spec)
    height, width = image_hw
    focal = 1.5 * max(height, width)
    intrinsics = np.array(
        [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]]
    )
    rotation = Rotation.from_euler(
        "xyz", [rng.uniform(-0.2, 0.2), rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.4)]
    ).as_matrix()
    camera = Camera(
        intrinsics,
        rotation,
        np.array([rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015), 0.69]),
        image_hw,
    )
    raster = rasterize(mesh, camera)
    texture = document_texture(seed + 100_000)
    background = rng.uniform(0.08, 0.45, size=3)
    source = np.broadcast_to(background, (height, width, 3)).copy().astype(np.float32)
    albedo = sample_texture(texture, raster.uv)
    unshaded = source.copy()
    unshaded[raster.valid] = albedo[raster.valid]
    light = np.array([rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), -1.0])
    light = light / np.linalg.norm(light)
    shading = 0.4 + 0.6 * np.abs(raster.normals @ light)
    source[raster.valid] = (albedo * shading[..., None])[raster.valid]
    nominal_uv = spec.uv()
    projector = None
    projector_xy = None

    if mode == "material":
        node_xyz = surface_nodes(mesh, mesh_spec, nominal_uv)
        material_uv = nominal_uv
        dot_mask = _material_pattern(raster.uv, spec, radius=rng.uniform(0.055, 0.09))
    else:
        projector = Camera(
            intrinsics,
            rotation,
            camera.translation + np.array([-0.08, 0.0, 0.0]),
            image_hw,
        )
        pattern_size = np.array([0.25 * width, 0.38 * height])
        pattern_center = np.array(
            [(width - 1) / 2 - focal * 0.08 / 0.69, (height - 1) / 2]
        )
        pattern_origin = pattern_center - 0.5 * pattern_size
        projector_xy = nominal_uv * pattern_size + pattern_origin
        origin, rays = projector.rays(projector_xy)
        node_xyz, material_uv, _ = intersect_mesh(mesh, origin, rays)
        projected_uv, projected_depth = projector.project(raster.xyz)
        lattice = (projected_uv - pattern_origin) / pattern_size
        dot_mask = _material_pattern(lattice, spec, radius=0.065)
        projector_raster = rasterize(mesh, projector)
        sampled_depth = cv2.remap(
            projector_raster.depth,
            np.nan_to_num(projected_uv[..., 0], nan=-1).astype(np.float32),
            np.nan_to_num(projected_uv[..., 1], nan=-1).astype(np.float32),
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        dot_mask &= np.abs(sampled_depth - projected_depth) < 0.003

    xy, visible = _visibility(mesh, camera, node_xyz)
    dot_mask &= raster.valid
    image = source.copy()
    marker_color = rng.uniform([0.1, 0.0, 0.35], [0.45, 0.2, 0.95])
    image[dot_mask] = marker_color
    occluded = np.zeros((height, width), dtype=bool)

    if rng.random() < occlusion_probability:
        center = np.array(
            [
                rng.integers(width // 4, 3 * width // 4),
                rng.integers(height // 4, 3 * height // 4),
            ]
        )
        half_extent = np.array(
            [
                rng.integers(width // 16, width // 7),
                rng.integers(height // 16, height // 7),
            ]
        )
        minimum = np.maximum(center - half_extent, 0)
        maximum = np.minimum(center + half_extent, [width, height])
        occluded[minimum[1] : maximum[1], minimum[0] : maximum[0]] = True
        occluder_color = rng.uniform(0.15, 0.85, size=3)
        source[occluded] = occluder_color
        unshaded[occluded] = occluder_color
        image[occluded] = occluder_color

    finite_xy = np.isfinite(xy).all(axis=-1)
    nearest = np.rint(np.nan_to_num(xy, nan=0.0)).astype(int)
    nearest[:, 0] = np.clip(nearest[:, 0], 0, width - 1)
    nearest[:, 1] = np.clip(nearest[:, 1], 0, height - 1)
    visible &= finite_xy & ~occluded[nearest[:, 1], nearest[:, 0]]
    glare_strength = 0.0

    if rng.random() < 0.25:
        glare_x, glare_y = np.meshgrid(np.arange(width), np.arange(height))
        center_x = rng.uniform(0.25 * width, 0.75 * width)
        center_y = rng.uniform(0.25 * height, 0.75 * height)
        glare_strength = float(rng.uniform(0.2, 0.65))
        radius = rng.uniform(0.06, 0.14) * min(height, width)
        glare = glare_strength * np.exp(
            -((glare_x - center_x) ** 2 + (glare_y - center_y) ** 2) / (2 * radius**2)
        )
        glare = glare * raster.valid
        image = np.minimum(image + glare[..., None], 1.0)
        source = np.minimum(source + glare[..., None], 1.0)

    blur_sigma = rng.uniform(0.0, 0.9)

    if blur_sigma > 0.05:
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)
        source = cv2.GaussianBlur(source, (0, 0), blur_sigma)
        unshaded = cv2.GaussianBlur(unshaded, (0, 0), blur_sigma)

    noise_sigma = rng.uniform(0.0, 0.015)
    image = image + rng.normal(0.0, noise_sigma, size=image.shape)
    source = source + rng.normal(0.0, noise_sigma, size=source.shape)
    crease_horizontal = np.zeros((spec.rows, spec.cols - 1), dtype=bool)
    crease_vertical = np.zeros((spec.rows - 1, spec.cols), dtype=bool)
    crease = shape_metadata["crease"]

    if abs(shape_metadata["fold_angle_rad"]) > 1e-6 and mode == "material":
        if shape_metadata["axis"] == 0:
            u = np.linspace(0.0, 1.0, spec.cols)
            crease_horizontal[:] = (u[:-1] <= crease) & (u[1:] >= crease)
        else:
            v = np.linspace(0.0, 1.0, spec.rows)
            crease_vertical[:] = ((v[:-1] <= crease) & (v[1:] >= crease))[:, None]

    metadata = {
        **shape_metadata,
        "seed": seed,
        "shape_seed": shape_seed,
        "glare_strength": glare_strength,
        "occluded_pixel_fraction": float(occluded.mean()),
        "geometry_id": f"strip-{shape_seed:08d}",
        "mode": mode,
        "coordinate_convention": "xy_integer_pixel_centers",
        "marker_channel": "synthetic_registered_auxiliary_rgb",
        "anchor_scheme": "corner_satellite_counts_1_2_3_4",
        "source_contains_markers": False,
        "blur_sigma_px": float(blur_sigma),
        "noise_sigma": float(noise_sigma),
    }
    return SyntheticSample(
        np.clip(image, 0.0, 1.0).astype(np.float32),
        np.clip(source, 0.0, 1.0).astype(np.float32),
        np.clip(unshaded, 0.0, 1.0).astype(np.float32),
        texture,
        xy,
        visible,
        material_uv,
        node_xyz,
        crease_horizontal,
        crease_vertical,
        camera,
        projector,
        projector_xy,
        metadata,
    )
