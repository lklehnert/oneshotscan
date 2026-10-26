"""Isolate the entire predicted foreground in a normalized image-coordinate frame."""

from dataclasses import dataclass

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image


@dataclass(frozen=True)
class Foreground:
    rgb: np.ndarray
    mask: np.ndarray
    unit_to_photo: np.ndarray
    photo_hw: tuple[int, int]

    @property
    def tensor_input(self):
        return np.concatenate((self.rgb, self.mask[..., None]), axis=-1)

    def heatmap_to_photo(self, heatmap, source_mask, *, positive_floor=1e-4):
        """Restore image-frame coordinates and reapply the exact source boundary."""
        heatmap = np.asarray(heatmap, dtype=np.float32)
        source_mask = np.asarray(source_mask)

        if (
            heatmap.shape != self.mask.shape
            or not np.isfinite(heatmap).all()
            or source_mask.shape != self.photo_hw
            or source_mask.dtype != np.bool_
            or not np.isfinite(positive_floor)
            or not 0 < positive_floor < 1
        ):
            raise ValueError("Heatmap projection needs finite scores and a source mask")

        height, width = heatmap.shape
        pixels_to_photo = self.unit_to_photo @ np.diag(
            [1 / (width - 1), 1 / (height - 1), 1]
        )
        result = cv2.warpPerspective(
            heatmap,
            pixels_to_photo,
            self.photo_hw[::-1],
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        result[~source_mask] = 0
        result[source_mask] = np.maximum(result[source_mask], positive_floor)
        return result


def isolate_foreground(photo, boundary, *, input_size=256, margin=2):
    """Use full mask bounds with padding measured in a 320-pixel reference frame.

    Native photos retain the encoder's training-time foreground margin. The
    minimum source-pixel padding also keeps small images away from crop edges.
    """
    photo = as_float_image(photo, copy=False)
    mask = np.asarray(boundary["mask"])

    if (
        photo.ndim != 3
        or photo.shape[-1] != 3
        or mask.shape != photo.shape[:2]
        or mask.dtype != np.bool_
        or not mask.any()
        or not isinstance(input_size, int)
        or isinstance(input_size, bool)
        or not 32 <= input_size <= 1024
        or not isinstance(margin, int)
        or isinstance(margin, bool)
        or margin < 1
    ):
        raise ValueError(
            "Foreground isolation needs RGB, a boolean mask and valid size"
        )

    reference_scale = max(1.0, max(photo.shape[:2]) / 320)
    margin = max(margin, round(margin * reference_scale))
    rows, columns = np.nonzero(mask)
    top = max(0, int(rows.min()) - margin)
    bottom = min(mask.shape[0], int(rows.max()) + margin + 1)
    left = max(0, int(columns.min()) - margin)
    right = min(mask.shape[1], int(columns.max()) + margin + 1)
    height, width = bottom - top, right - left

    if min(height, width) < 3:
        raise ValueError("The predicted foreground is too small to encode")

    local_mask = mask[top:bottom, left:right]
    local_rgb = photo[top:bottom, left:right] * local_mask[..., None]
    unit_to_photo = np.array(
        [[width - 1, 0, left], [0, height - 1, top], [0, 0, 1]], dtype=float
    )
    local_to_pixels = np.diag(
        [(input_size - 1) / (width - 1), (input_size - 1) / (height - 1), 1]
    )
    prepared_rgb = cv2.warpPerspective(
        local_rgb, local_to_pixels, (input_size, input_size), flags=cv2.INTER_LINEAR
    )
    prepared_mask = cv2.warpPerspective(
        local_mask.astype(np.uint8),
        local_to_pixels,
        (input_size, input_size),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    prepared_rgb[~prepared_mask] = 0
    return Foreground(
        prepared_rgb.astype(np.float32), prepared_mask, unit_to_photo, photo.shape[:2]
    )
