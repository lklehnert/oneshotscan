"""Restore source-pixel proportions for photo-only training compositions."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from oneshotscan.data.rgb_data import RGBPages, file_hash, safe_path


def letterbox_sample(sample, source_hw, output_hw):
    """Undo square-cache stretching before ordinary square-pixel augmentation."""
    source_hw = np.asarray(source_hw, dtype=int)
    output_hw = np.asarray(output_hw, dtype=int)
    original_hw = np.asarray(sample["blank"].shape[:2], dtype=int)

    if (
        source_hw.shape != (2,)
        or output_hw.shape != (2,)
        or min(source_hw) < 2
        or min(output_hw) < 32
        or sample["visible"].shape != tuple(original_hw)
        or sample["material_uv"].shape != (*original_hw, 2)
    ):
        raise ValueError(
            "Capture letterboxing requires matched pixel fields and valid dimensions"
        )

    scale = float(np.min(output_hw / source_hw))
    fitted_hw = np.maximum(2, np.rint(source_hw * scale).astype(int))
    offset_hw = (output_hw - fitted_hw) // 2
    blank = sample["blank"]
    outside = ~sample["visible"].astype(bool)
    background = np.median(blank[outside], axis=0) if outside.any() else np.full(3, 51)
    result = dict(sample)
    result["blank"] = np.empty((*output_hw, 3), dtype=blank.dtype)
    result["blank"][:] = background
    result["material_uv"] = np.zeros((*output_hw, 2), dtype=np.float32)
    result["visible"] = np.zeros(tuple(output_hw), dtype=bool)
    region = tuple(
        slice(int(start), int(start + size))
        for start, size in zip(offset_hw, fitted_hw, strict=True)
    )
    result["blank"][region] = cv2.resize(
        blank, tuple(fitted_hw[::-1]), interpolation=cv2.INTER_AREA
    )
    result["material_uv"][region] = cv2.resize(
        sample["material_uv"], tuple(fitted_hw[::-1]), interpolation=cv2.INTER_LINEAR
    )
    valid = cv2.resize(
        sample["visible"].astype(np.float32),
        tuple(fitted_hw[::-1]),
        interpolation=cv2.INTER_LINEAR,
    )
    result["visible"][region] = valid >= 1 - 1e-6
    xy_scale = fitted_hw[::-1] / original_hw[::-1]
    result["xy"] = ((sample["xy"] + 0.5) * xy_scale - 0.5 + offset_hw[::-1]).astype(
        np.float32
    )
    return result


class CaptureRGBPages(RGBPages):
    """Use native frame dimensions for synthesis, never as inference metadata."""

    def __init__(self, manifest, split, native_rgb_root, *, seed=101):
        super().__init__(manifest, split, seed=seed)
        root = Path(native_rgb_root)
        self.frame_receipts = []

        for index, entry in enumerate(self.entries):
            if entry["source_dataset"] == "doc3d":
                self.frame_receipts.append(
                    {
                        "id": entry["id"],
                        "source_hw": list(self.input_hw),
                        "policy": "square Doc3D source; no shape restoration",
                    }
                )
                continue

            path = safe_path(root, entry["id"] + ".png")
            digest = file_hash(path)

            if digest != entry["source_rgb_sha256"]:
                raise ValueError(
                    "Capture aspect source differs from the recorded RGB asset"
                )

            with Image.open(path) as image:
                source_hw = (image.height, image.width)

            self.samples[index] = letterbox_sample(
                self.samples[index], source_hw, self.input_hw
            )
            self.frame_receipts.append(
                {
                    "id": entry["id"],
                    "source_hw": list(source_hw),
                    "source_rgb_sha256": digest,
                    "policy": "source proportions restored with letterboxing",
                }
            )

    def composition(self, index, **kwargs):
        if "isotropic_augmentation" in kwargs:
            raise ValueError("Capture RGB pages always use isotropic augmentation")

        return super().composition(index, isotropic_augmentation=True, **kwargs)
