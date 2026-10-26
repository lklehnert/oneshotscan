"""Render virtual coded UV references through an annotated material-to-image mesh."""

import cv2
import numpy as np

from oneshotscan.geometry.camera import Camera
from oneshotscan.markers.coded_reference import (
    CODE_CENTERS_RC,
    CODE_HALF_SIZE,
    QUIET_HALF_SIZE,
)
from oneshotscan.geometry.render import Mesh, rasterize, sample_texture
from oneshotscan.geometry.resample import as_float_image, bilinear_samples


def _code_texture(identifier: int) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, identifier, 192, borderBits=1)
    marker = np.pad(marker, 32, constant_values=255)
    value = marker.astype(np.float32)[..., None] / 255.0
    dark = np.array([0.02, 0.04, 0.20], dtype=np.float32)
    fluorescent = np.array([0.10, 0.85, 1.0], dtype=np.float32)
    return dark + value * (fluorescent - dark)


def _axis_knots(center: float) -> np.ndarray:
    lower = center - QUIET_HALF_SIZE
    upper = center + QUIET_HALF_SIZE
    return np.unique(
        np.concatenate(
            ([lower], np.arange(np.ceil(lower), np.floor(upper) + 1), [upper])
        )
    )


def _patch_mesh(
    dense_xy: np.ndarray,
    row: float,
    column: float,
) -> Mesh:
    rows, columns = np.meshgrid(_axis_knots(row), _axis_knots(column), indexing="ij")
    nominal = np.stack((columns, rows), axis=-1)
    mapped, inside = bilinear_samples(dense_xy, nominal.reshape(-1, 2))

    if not inside.all():
        raise ValueError("A virtual coded-reference patch leaves the annotated grid")

    uv = nominal - [column - QUIET_HALF_SIZE, row - QUIET_HALF_SIZE]
    uv = uv.reshape(-1, 2) / (2 * QUIET_HALF_SIZE)
    vertices = np.arange(rows.size).reshape(rows.shape)
    first = np.stack(
        (vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, :-1]), axis=-1
    ).reshape(-1, 3)
    second = np.stack(
        (vertices[1:, 1:], vertices[1:, :-1], vertices[:-1, 1:]), axis=-1
    ).reshape(-1, 3)
    triangles = np.concatenate((first, second))
    xyz = np.column_stack((mapped, np.ones(len(mapped))))
    return Mesh(xyz, uv, triangles)


def overlay_reference_codes(
    image: np.ndarray,
    dense_xy: np.ndarray,
    *,
    visibility_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Return a virtual marker exposure and its exact changed-pixel mask.

    The annotated grid is used only while synthesizing the exposure. Inference
    decodes the resulting image without receiving these rendering coordinates.
    The clean RGB source plane is outside this function and remains unchanged.
    """
    image = as_float_image(image)
    dense_xy = np.asarray(dense_xy, dtype=float)

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Virtual coded references require an RGB marker exposure")

    if dense_xy.shape != (89, 61, 2) or not np.isfinite(dense_xy).all():
        raise ValueError(
            "UVDoc code synthesis needs a finite 89x61 image-coordinate grid"
        )

    if visibility_mask is not None and visibility_mask.shape != image.shape[:2]:
        raise ValueError("Synthesis visibility and image dimensions must match")

    output = image.copy()
    changed = np.zeros(image.shape[:2], dtype=bool)
    records = []

    for identifier, (row, column) in enumerate(CODE_CENTERS_RC):
        mesh = _patch_mesh(dense_xy, row, column)
        projected = mesh.xyz[:, :2]
        edges_first = projected[mesh.triangles[:, 1]] - projected[mesh.triangles[:, 0]]
        edges_second = projected[mesh.triangles[:, 2]] - projected[mesh.triangles[:, 0]]
        areas = (
            edges_first[:, 0] * edges_second[:, 1]
            - edges_first[:, 1] * edges_second[:, 0]
        )

        if not (np.all(areas > 1e-8) or np.all(areas < -1e-8)):
            records.append(
                {"id": identifier, "rendered": False, "reason": "local mesh folds over"}
            )
            continue

        minimum = np.maximum(np.floor(projected.min(axis=0)).astype(int) - 1, 0)
        maximum = np.minimum(
            np.ceil(projected.max(axis=0)).astype(int) + 2,
            np.array(image.shape[1::-1]),
        )

        if np.any(maximum <= minimum):
            records.append(
                {"id": identifier, "rendered": False, "reason": "patch outside image"}
            )
            continue

        width, height = maximum - minimum
        intrinsics = np.array(
            [[1, 0, -minimum[0]], [0, 1, -minimum[1]], [0, 0, 1]], dtype=float
        )
        camera = Camera(intrinsics, np.eye(3), np.zeros(3), (int(height), int(width)))
        raster = rasterize(mesh, camera)
        region = np.s_[minimum[1] : maximum[1], minimum[0] : maximum[0]]
        valid = raster.valid.copy()

        if visibility_mask is not None:
            valid &= visibility_mask[region]

        texture = sample_texture(_code_texture(identifier), raster.uv)
        gain = np.clip(image[region][..., 2:3] / 0.8, 0.5, 1.15)
        texture = np.clip(texture * gain, 0.0, 1.0)
        output[region][valid] = texture[valid]
        changed[region] |= valid
        nominal_corners = np.array(
            [
                [column - CODE_HALF_SIZE, row - CODE_HALF_SIZE],
                [column + CODE_HALF_SIZE, row - CODE_HALF_SIZE],
                [column + CODE_HALF_SIZE, row + CODE_HALF_SIZE],
                [column - CODE_HALF_SIZE, row + CODE_HALF_SIZE],
            ]
        )
        corners, _ = bilinear_samples(dense_xy, nominal_corners)
        records.append(
            {
                "id": identifier,
                "rendered": bool(valid.any()),
                "changed_pixels": int(valid.sum()),
                "rendered_corners_xy": corners.tolist(),
                "scope": "geometry-derived virtual code, not a real UV capture",
            }
        )

    return output, changed, records
