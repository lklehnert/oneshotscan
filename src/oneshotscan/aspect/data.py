"""Image-only aspect supervision with physically consistent material subpages."""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from oneshotscan.aspect.image import prepare_aspect_inputs
from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.boundary.model import (
    contour_corners,
    load_boundary_checkpoint,
    predict_boundary,
)
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.data.capture_rgb import CaptureRGBPages
from oneshotscan.geometry.resample import bilinear_samples


def boundary_from_mask(mask):
    binary = (np.asarray(mask) >= 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        raise ValueError("Aspect supervision has no visible page")

    contour = max(contours, key=cv2.contourArea)
    return {
        "mask": binary.astype(bool),
        "contour_xy": contour[:, 0].astype(float),
        "corners_xy": contour_corners(contour),
    }


def cut_material_subpage(image, mask, xy, xyz, material_uv, rng, *, desired_ratio):
    """Cut an actual rectangular material region; do not relabel a stretched photo."""
    width, height = material_dimensions(xyz)

    if not np.isfinite(desired_ratio) or not 0.3 <= desired_ratio <= 3:
        raise ValueError("Subpage augmentation needs a supported positive ratio")

    original_ratio = width / height
    spans = np.array(
        [min(1, desired_ratio / original_ratio), min(1, original_ratio / desired_ratio)]
    )
    spans *= rng.uniform(0.75, 1)
    lower = rng.uniform(0, 1 - spans)
    upper = lower + spans
    inside = (
        (np.asarray(mask) >= 0.5)
        & (material_uv[..., 0] >= lower[0])
        & (material_uv[..., 0] <= upper[0])
        & (material_uv[..., 1] >= lower[1])
        & (material_uv[..., 1] <= upper[1])
    )

    if inside.sum() < 128:
        raise ValueError("The material subpage has too few observed pixels")

    row, column = np.meshgrid(
        np.linspace(lower[1], upper[1], xyz.shape[0]),
        np.linspace(lower[0], upper[0], xyz.shape[1]),
        indexing="ij",
    )
    coordinates = np.stack((column * (xyz.shape[1] - 1), row * (xyz.shape[0] - 1)), -1)
    cropped_xy, _ = bilinear_samples(xy, coordinates)
    cropped_xyz, _ = bilinear_samples(xyz, coordinates)
    exterior = np.asarray(mask) < 0.1

    if not exterior.any():
        raise ValueError("Subpage augmentation requires an observed background")

    background = np.median(image[exterior], axis=0)
    if float(np.max(background)) < 0.05:
        raise ValueError(
            "Subpage augmentation excludes nearly black background captures"
        )

    cut = image.copy()
    cut[~inside] = background
    return cut, inside, cropped_xy, cropped_xyz


def oriented_material_ratio(xy, xyz):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(-1)))
    width, height = material_dimensions(np.rot90(xyz, origin))
    ratio = float(width / height)

    if not np.isfinite(ratio) or not 0.2 <= ratio <= 5:
        raise ValueError("Material aspect label is outside supported proportions")

    return ratio


class ImageAspectPages(Dataset):
    def __init__(
        self,
        manifest,
        split,
        *,
        input_size=256,
        seed=211,
        boundary_checkpoint=None,
        native_rgb_root=None,
    ):
        self.pages = (
            RGBPages(manifest, split, seed=seed)
            if native_rgb_root is None
            else CaptureRGBPages(manifest, split, native_rgb_root, seed=seed)
        )
        self.split = split
        self.input_size = input_size
        self.rng = self.pages.rng
        self.boundary = None

        if split == "validation" and boundary_checkpoint is None:
            raise ValueError(
                "Image-only aspect validation requires an RGB boundary predictor"
            )

        if boundary_checkpoint is not None:
            self.boundary, _ = load_boundary_checkpoint(boundary_checkpoint)
            self.boundary.eval()

        self.fixed = None

        if split == "validation":
            self.fixed = [self.item(index) for index in range(len(self))]

    def __len__(self):
        multiplier = 3 if self.split == "validation" else 1
        return len(self.pages) * multiplier

    def item(self, index):
        source_index = index // 3 if self.split == "validation" else index
        variant = (
            index % 3 if self.split == "validation" else int(self.rng.random() > 0.3)
        )
        entry = self.pages.entries[source_index]
        image, mask, xy, geometry = self.pages.composition(
            source_index, return_geometry=True
        )
        xyz = self.pages.samples[source_index]["xyz"].copy()
        rng = (
            self.rng if self.split == "train" else np.random.default_rng(30000 + index)
        )
        identifier = f"{entry['id']}-subpage-{variant}"
        skipped_augmentation = ""

        try:
            if variant:
                desired_ratio = float(np.exp(rng.uniform(np.log(0.42), np.log(2.4))))
                try:
                    image, mask, xy, xyz = cut_material_subpage(
                        image,
                        mask,
                        xy,
                        xyz,
                        geometry["material_uv"],
                        rng,
                        desired_ratio=desired_ratio,
                    )
                except ValueError as error:
                    if self.split != "train":
                        raise

                    # An unavailable augmentation does not invalidate the source page.
                    skipped_augmentation = str(error)
                    variant = 0
                    identifier = f"{entry['id']}-subpage-0"

            ratio = oriented_material_ratio(xy, xyz)
            boundary = (
                boundary_from_mask(mask)
                if self.boundary is None
                else predict_boundary(self.boundary, image)
            )
            rgb, foreground, features = prepare_aspect_inputs(
                image, boundary, input_size=self.input_size
            )
        except ValueError as error:
            return {
                "id": identifier,
                "rejected": True,
                "reason": str(error),
                "variant": variant,
            }

        return {
            "id": identifier,
            "rejected": False,
            "variant": variant,
            "image": rgb,
            "mask": foreground,
            "boundary_features": features,
            "log_ratio": torch.tensor(np.log(ratio), dtype=torch.float32),
            "skipped_augmentation": skipped_augmentation,
        }

    def __getitem__(self, index):
        return self.fixed[index] if self.fixed is not None else self.item(index)
