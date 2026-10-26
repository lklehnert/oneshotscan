"""Source-native UVDoc RGB compositions for post-training development checks."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from oneshotscan.geometry.calibration import rotate_intrinsics
from oneshotscan.geometry.camera import Camera
from oneshotscan.data.io import read_rgb
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.geometry.render import Mesh, rasterize, sample_texture
from oneshotscan.data.rgb_data import INPUT_HW, file_hash, safe_path


def native_rgb_path(pages, index, rgb_root):
    entry = pages.entries[index]

    if pages.split != "validation" or entry["source_dataset"] != "uvdoc-raw":
        raise ValueError("Native RGB checks require held-out UVDoc compositions")

    path = safe_path(Path(rgb_root), entry["id"] + ".png")

    if file_hash(path) != entry.get("source_rgb_sha256"):
        raise ValueError("Native RGB capture differs from the prepared corpus source")

    return path


def native_source_hw(pages, index, rgb_root):
    path = native_rgb_path(pages, index, rgb_root)

    with Image.open(path) as image:
        return image.height, image.width


def native_validation_composition(
    pages,
    index,
    rgb_root,
    *,
    intrinsics=None,
    isotropic_augmentation=False,
    return_reference=False,
):
    """Render at capture resolution using original blank RGB and texture pixels.

    Geometry annotations define synthesis and scoring labels. The scanner
    receives only the composed RGB. Optional calibration transformations support
    synthesis diagnostics. Isotropic augmentation preserves square-pixel capture
    proportions; the legacy mode independently scales the image axes.
    """
    path = native_rgb_path(pages, index, rgb_root)
    sample = pages.samples[index]
    blank = read_rgb(path)
    source_hw = blank.shape[:2]
    xy = resize_points(sample["xy"], getattr(pages, "input_hw", INPUT_HW), source_hw)
    spec = GridSpec(*xy.shape[:2])
    mesh = Mesh(
        np.column_stack((xy.reshape(-1, 2), np.ones(spec.count))),
        spec.uv(),
        spec.triangles(),
    )
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), source_hw)
    raster = rasterize(mesh, camera)
    texture_index = index % len(pages.texture_pixels)
    texture = sample_texture(pages.texture_pixels[texture_index], raster.uv)
    visible = raster.valid
    image = blank.copy()
    image[visible] = (0.75 * texture[visible] + 0.25 * blank[visible]) * blank[visible]
    background = (
        np.median(blank[~visible], axis=0) if (~visible).any() else np.full(3, 0.2)
    )
    mask = visible.astype(np.float32)
    rng = np.random.default_rng(10000 + index)
    turns = int(rng.integers(4))
    calibration = None

    if intrinsics is not None:
        calibration, _ = rotate_intrinsics(intrinsics, source_hw, turns)

    image = np.rot90(image, turns).copy()
    mask = np.rot90(mask, turns).copy()

    if return_reference:
        reference_blank = np.rot90(blank, turns).copy()

    height, width = source_hw

    for _ in range(turns):
        xy = np.stack((xy[..., 1], width - 1 - xy[..., 0]), axis=-1)
        height, width = width, height

    scale_x, scale_y = rng.uniform(0.65, 1.02, 2)

    if isotropic_augmentation:
        scale_y = scale_x

    transform = np.array(
        [
            [scale_x, 0, (width - 1) * (1 - scale_x) / 2],
            [0, scale_y, (height - 1) * (1 - scale_y) / 2],
        ],
        dtype=np.float32,
    )
    image = cv2.warpAffine(
        image, transform, (width, height), borderValue=tuple(map(float, background))
    )
    mask = cv2.warpAffine(mask, transform, (width, height))
    xy = xy @ transform[:, :2].T + transform[:, 2]
    gain = float(rng.uniform(0.7, 1.15))
    exposed = image * gain

    if return_reference:
        reference_blank = cv2.warpAffine(
            reference_blank,
            transform,
            (width, height),
            borderValue=tuple(map(float, background)),
        )
        illumination = reference_blank * gain
        support = (
            (mask >= 1 - 1e-6)
            & (reference_blank.min(axis=-1) > 0.03)
            & (reference_blank.max(axis=-1) < 0.99)
            & (exposed.max(axis=-1) < 0.995)
        )
        target = np.ones_like(image)
        target[support] = np.clip(
            0.97 * exposed[support] / np.maximum(illumination[support], 1e-6),
            0,
            1,
        )
        reference = {
            "target_rgb": target,
            "illumination_rgb": illumination.astype(np.float32),
            "support": support,
            "physical_albedo_reference": False,
        }

    image = np.clip(exposed, 0, 1).astype(np.float32)
    receipt = {
        "source_rgb_sha256": file_hash(path),
        "source_rgb_hw": list(source_hw),
        "composition_hw": list(image.shape[:2]),
        "texture_sha256": pages.textures[texture_index]["sha256"],
        "texture_hw": list(pages.texture_pixels[texture_index].shape[:2]),
        "geometry_annotation_role": "composition synthesis and scoring only",
        "pixels_upscaled_from_320_composition": False,
        "quarter_turns_ccw": turns,
        "affine": transform.tolist(),
        "exposure_gain": gain,
        "isotropic_augmentation": bool(isotropic_augmentation),
    }
    result = (image, mask, xy)

    if calibration is not None:
        result += (np.vstack((transform, [0, 0, 1])) @ calibration,)

    if return_reference:
        result += (reference,)

    return (*result, receipt)
