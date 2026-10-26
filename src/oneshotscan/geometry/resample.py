"""Original-pixel bilinear and mip-assisted anisotropic reference resampling."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.grid import resize_points


@dataclass(frozen=True)
class Resampled:
    image: NDArray
    valid: NDArray
    diagnostics: dict


def as_float_image(image: NDArray, *, copy: bool = True) -> NDArray:
    image = np.asarray(image)

    if image.ndim not in {2, 3} or min(image.shape[:2]) < 1:
        raise ValueError("Expected a nonempty grayscale or channel-last image")

    if image.dtype == np.uint8:
        result = image.astype(np.float32) / 255.0
    elif image.dtype == np.uint16:
        result = image.astype(np.float32) / 65535.0
    elif np.issubdtype(image.dtype, np.floating):
        result = image.astype(np.float32, copy=copy)
    else:
        raise ValueError("Images must be uint8, uint16, or normalized floating point")

    if not np.isfinite(result).all() or np.any((result < 0.0) | (result > 1.0)):
        raise ValueError("Image values must be finite and lie in [0, 1]")

    return result


def bilinear_samples(image: NDArray, xy: NDArray) -> tuple[NDArray, NDArray]:
    """Sample integer-centered pixels without OpenCV's interpolation-table rounding."""
    image = np.asarray(image)
    xy = np.asarray(xy, dtype=float)
    height, width = image.shape[:2]
    finite = np.isfinite(xy).all(axis=-1)
    valid = (
        finite
        & (xy[..., 0] >= -1e-5)
        & (xy[..., 0] <= width - 1 + 1e-5)
        & (xy[..., 1] >= -1e-5)
        & (xy[..., 1] <= height - 1 + 1e-5)
    )
    safe = np.nan_to_num(xy, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(safe[..., 0], 0.0, width - 1)
    y = np.clip(safe[..., 1], 0.0, height - 1)
    left = np.floor(x).astype(np.int64)
    top = np.floor(y).astype(np.int64)
    right = np.minimum(left + 1, width - 1)
    bottom = np.minimum(top + 1, height - 1)
    horizontal = x - left
    vertical = y - top

    if image.ndim == 3:
        horizontal = horizontal[..., None]
        vertical = vertical[..., None]

    sampled = (
        (1.0 - vertical) * (1.0 - horizontal) * image[top, left]
        + (1.0 - vertical) * horizontal * image[top, right]
        + vertical * (1.0 - horizontal) * image[bottom, left]
        + vertical * horizontal * image[bottom, right]
    )
    return sampled, valid


def masked_bilinear_samples(
    image: NDArray,
    xy: NDArray,
    source_mask: NDArray,
    *,
    source_origin_xy: tuple[int, int] = (0, 0),
) -> tuple[NDArray, NDArray]:
    """Renormalize existing bilinear taps over observed source support."""
    mask = np.asarray(source_mask)

    if mask.shape != image.shape[:2] or mask.dtype != np.bool_:
        raise ValueError("Source mask must be boolean and match source dimensions")

    weight, inside = bilinear_samples(mask.astype(np.float32), xy)
    mask_channels = mask[..., None] if image.ndim == 3 else mask
    numerator, _ = bilinear_samples(image * mask_channels, xy)
    denominator = weight[..., None] if image.ndim == 3 else weight
    sampled = numerator / np.maximum(denominator, 1e-12)
    supported = weight > 1e-8
    outside_edge = inside & ~supported

    if outside_edge.any() and mask.any():
        # Clamp the one-pixel geometric uncertainty ring to actual edge pixels.
        # This repeats observed source pixels without shrinking the page map.
        # Larger gaps remain invalid; this is not a missing-texture interpolator.
        _, nearest = distance_transform_edt(~mask, return_indices=True)
        queries = np.asarray(xy)[outside_edge]
        # Round in the original image frame: half-even rounding changes parity
        # when an odd-valued crop origin is subtracted before rounding.
        origin = np.asarray(source_origin_xy, dtype=np.int64)
        indices = np.rint(queries + origin).astype(int) - origin
        indices[:, 0] = indices[:, 0].clip(0, mask.shape[1] - 1)
        indices[:, 1] = indices[:, 1].clip(0, mask.shape[0] - 1)
        row = nearest[0, indices[:, 1], indices[:, 0]]
        column = nearest[1, indices[:, 1], indices[:, 0]]
        distance = np.linalg.norm(queries - np.stack((column, row), axis=-1), axis=-1)
        close = distance <= 2.0
        replacement = sampled[outside_edge].copy()
        replacement[close] = image[row[close], column[close]]
        sampled[outside_edge] = replacement
        supported[outside_edge] = close

    return sampled, inside & supported


def _pyramid(image: NDArray) -> list[NDArray]:
    pyramid = [image]

    while min(pyramid[-1].shape[:2]) > 1:
        height, width = pyramid[-1].shape[:2]
        size = (max(1, width // 2), max(1, height // 2))
        level = cv2.resize(pyramid[-1], size, interpolation=cv2.INTER_AREA)

        if image.ndim == 3 and level.ndim == 2:
            level = level[..., None]

        pyramid.append(level)

    return pyramid


def _anisotropic_samples(
    source: NDArray,
    backward: BackwardMap,
    max_anisotropy: int,
) -> tuple[NDArray, dict]:
    height, width = backward.valid.shape
    channels = 1 if source.ndim == 2 else source.shape[-1]
    expanded_source = source[..., None] if source.ndim == 2 else source
    safe_xy = np.nan_to_num(backward.xy, nan=0.0, posinf=0.0, neginf=0.0)
    derivative_y, derivative_x = np.gradient(safe_xy, axis=(0, 1))
    jacobian = np.stack((derivative_x, derivative_y), axis=-1)
    _, singular_values, _ = np.linalg.svd(jacobian)
    major = singular_values[..., 0]
    minor = singular_values[..., 1]
    minor_lod = np.floor(np.log2(np.maximum(minor, 1.0)))
    anisotropy_lod = np.ceil(np.log2(np.maximum(major / max_anisotropy, 1.0)))
    mask = backward.source_mask
    pyramid = _pyramid(
        expanded_source if mask is None else expanded_source * mask[..., None]
    )
    mask_pyramid = _pyramid(mask.astype(np.float32)) if mask is not None else None
    lod = np.clip(np.maximum(minor_lod, anisotropy_lod), 0, len(pyramid) - 1).astype(
        int
    )
    direct, _ = (
        bilinear_samples(expanded_source, backward.xy)
        if mask is None
        else masked_bilinear_samples(expanded_source, backward.xy, mask)
    )
    output = direct.reshape(-1, channels).copy()
    filtered = (major > 1.05) & backward.valid
    flattened_xy = backward.xy.reshape(-1, 2)
    flattened_jacobian = jacobian.reshape(-1, 2, 2)
    original_hw = source.shape[:2]
    maximum_taps = 0

    for level_index, level in enumerate(pyramid):
        indices = np.flatnonzero(filtered.ravel() & (lod.ravel() == level_index))

        if len(indices) == 0:
            continue

        coordinates = resize_points(flattened_xy[indices], original_hw, level.shape[:2])
        scale = np.array(level.shape[1::-1]) / np.array(original_hw[::-1])
        local_jacobian = flattened_jacobian[indices] * scale[None, :, None]
        axes, footprint, _ = np.linalg.svd(local_jacobian)
        footprint = np.maximum(footprint, 1.0)
        tap_counts = np.clip(
            np.ceil(2.0 * footprint).astype(int), 2, 2 * max_anisotropy
        )
        combinations = np.unique(tap_counts, axis=0)

        for count_major, count_minor in combinations:
            selected = np.flatnonzero(
                (tap_counts[:, 0] == count_major) & (tap_counts[:, 1] == count_minor)
            )
            centers = coordinates[selected]
            local_axes = axes[selected]
            local_footprint = footprint[selected]
            accumulated = np.zeros((len(selected), channels))
            total_weight = np.zeros(len(selected))
            taps = 0

            for first in range(count_major):
                along_major = 2.0 * (first + 0.5) / count_major - 1.0

                for second in range(count_minor):
                    along_minor = 2.0 * (second + 0.5) / count_minor - 1.0
                    radius_squared = along_major**2 + along_minor**2

                    if radius_squared > 1.0:
                        continue

                    offset = (
                        local_axes[..., 0]
                        * (local_footprint[:, 0] * along_major)[:, None]
                        + local_axes[..., 1]
                        * (local_footprint[:, 1] * along_minor)[:, None]
                    )
                    samples, inside = bilinear_samples(level, centers + offset)
                    weight = np.exp(-2.0 * radius_squared) * inside
                    accumulated += samples * weight[:, None]

                    if mask_pyramid is not None:
                        support, _ = bilinear_samples(
                            mask_pyramid[level_index], centers + offset
                        )
                        weight = weight * support

                    total_weight += weight
                    taps += 1

            destination = indices[selected]
            has_samples = total_weight > 0.0
            output[destination[has_samples]] = (
                accumulated[has_samples] / total_weight[has_samples, None]
            )
            maximum_taps = max(maximum_taps, taps)

    diagnostics = {
        "filter": "mip-assisted-elliptical-quadrature",
        "max_anisotropy": max_anisotropy,
        "maximum_taps": maximum_taps,
        "filtered_fraction": float(filtered.mean()),
        "maximum_mip_level": (
            int(lod[backward.valid].max()) if backward.valid.any() else 0
        ),
    }
    output = output.reshape(height, width, channels)
    return (output[..., 0] if source.ndim == 2 else output), diagnostics


def resample(
    source: NDArray,
    backward: BackwardMap,
    *,
    filter_name: str = "bilinear",
    max_anisotropy: int = 8,
    invalid_value: float = 1.0,
) -> Resampled:
    source = as_float_image(source)

    if filter_name not in {"bilinear", "anisotropic"}:
        raise ValueError("Filter must be bilinear or anisotropic")

    if max_anisotropy < 1 or not 0.0 <= invalid_value <= 1.0:
        raise ValueError("Invalid filtering parameters")

    sampled, inside = (
        bilinear_samples(source, backward.xy)
        if backward.source_mask is None
        else masked_bilinear_samples(source, backward.xy, backward.source_mask)
    )
    valid = backward.valid & inside
    diagnostics = {"filter": "bilinear"}

    if filter_name == "anisotropic":
        if min(backward.valid.shape) < 2:
            raise ValueError("Anisotropic filtering needs at least a 2 by 2 output")

        sampled, diagnostics = _anisotropic_samples(source, backward, max_anisotropy)

    sampled[~valid] = invalid_value
    diagnostics["valid_fraction"] = float(valid.mean())
    diagnostics["source_support"] = (
        "all source pixels"
        if backward.source_mask is None
        else "observed paper pixels; renormalized taps and at most 2px edge clamp"
    )
    return Resampled(sampled.astype(np.float32), valid, diagnostics)


def resample_bilinear_tiled(
    source: NDArray,
    backward: BackwardMap,
    *,
    tile_rows: int = 128,
    invalid_value: float = 1.0,
) -> Resampled:
    """Sample strips with source-space halos and bounded per-strip temporaries.

    The returned image and supplied dense map still require storage proportional
    to output pixels. Each strip crops its source footprint with a three-pixel
    halo, which preserves the mask-aware sampler's two-pixel edge support.
    """
    if (
        not isinstance(tile_rows, int)
        or isinstance(tile_rows, bool)
        or tile_rows < 1
        or not 0 <= invalid_value <= 1
    ):
        raise ValueError("Tile rows must be a positive integer and fill in [0, 1]")

    source = as_float_image(source, copy=False)

    if backward.source_mask is not None and (
        backward.source_mask.shape != source.shape[:2]
    ):
        raise ValueError("Source mask must match source dimensions")

    height, width = backward.valid.shape
    image = np.full((height, width, *source.shape[2:]), invalid_value, dtype=np.float32)
    valid = np.zeros((height, width), dtype=bool)
    maximum_source_pixels = 0
    maximum_tile_pixels = 0
    source_height, source_width = source.shape[:2]

    for start in range(0, height, tile_rows):
        stop = min(start + tile_rows, height)
        xy = backward.xy[start:stop]
        finite = backward.valid[start:stop] & np.isfinite(xy).all(axis=-1)

        if not finite.any():
            continue

        minimum = np.floor(xy[finite].min(axis=0)).astype(np.int64) - 3
        maximum = np.ceil(xy[finite].max(axis=0)).astype(np.int64) + 4
        left, top = np.maximum(minimum, 0)
        right, bottom = np.minimum(maximum, [source_width, source_height])

        if left >= right or top >= bottom:
            continue

        region = np.s_[top:bottom, left:right]
        mask = backward.source_mask
        local_xy = xy.astype(np.float64) - [left, top]
        sampled, inside = (
            bilinear_samples(source[region], local_xy)
            if mask is None
            else masked_bilinear_samples(
                source[region],
                local_xy,
                mask[region],
                source_origin_xy=(int(left), int(top)),
            )
        )
        local_valid = backward.valid[start:stop] & inside
        sampled[~local_valid] = invalid_value
        image[start:stop] = sampled
        valid[start:stop] = local_valid
        maximum_source_pixels = max(
            maximum_source_pixels, int((right - left) * (bottom - top))
        )
        maximum_tile_pixels = max(maximum_tile_pixels, (stop - start) * width)

    return Resampled(
        image,
        valid,
        {
            "filter": "bilinear",
            "evaluation": "source-footprint-cropped row tiles",
            "tile_rows": tile_rows,
            "maximum_tile_pixels": maximum_tile_pixels,
            "maximum_source_roi_pixels": maximum_source_pixels,
            "valid_fraction": float(valid.mean()),
            "source_support": (
                "all source pixels"
                if backward.source_mask is None
                else "observed paper pixels; renormalized taps and at most 2px edge clamp"
            ),
        },
    )


def interpolate_visible_dots(
    source: NDArray, marker_mask: NDArray, *, radius_px: float = 3.0
) -> tuple[NDArray, NDArray]:
    """Classical local inpainting; covered characters cannot be recovered faithfully."""
    source = as_float_image(source)
    marker_mask = np.asarray(marker_mask, dtype=bool)

    if marker_mask.shape != source.shape[:2] or radius_px <= 0.0:
        raise ValueError("A source-sized mask and a positive radius are required")

    encoded = np.rint(source * 255.0).astype(np.uint8)
    interpolated = (
        cv2.inpaint(
            encoded, marker_mask.astype(np.uint8), radius_px, cv2.INPAINT_TELEA
        ).astype(np.float32)
        / 255.0
    )
    result = source.copy()
    result[marker_mask] = interpolated[marker_mask]
    return result, marker_mask.copy()
