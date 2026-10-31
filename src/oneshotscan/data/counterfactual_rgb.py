"""Paired training photographs with fixed geometry and varied page appearance."""

import cv2
import numpy as np

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.geometry.render import sample_texture
from oneshotscan.geometry.resample import as_float_image, bilinear_samples


def analysis_frame(photo, edge, *, physical_hw=None, background=None):
    """Letterbox RGB and return its exact pixel-center affine transformation.

    Prepared training caches have square arrays. Their recorded native frame
    proportions restore the camera-image shape before this shared letterboxing.
    Inference uses only the dimensions of the supplied RGB array.
    """
    photo = as_float_image(photo, copy=False)
    physical_hw = tuple(photo.shape[:2] if physical_hw is None else physical_hw)

    if (
        photo.ndim != 3
        or photo.shape[-1] != 3
        or type(edge) is not int
        or edge < 32
        or len(physical_hw) != 2
        or any(type(size) is not int or size < 2 for size in physical_hw)
    ):
        raise ValueError("Analysis frames require RGB and valid pixel dimensions")

    if background is None:
        border = np.concatenate((photo[0], photo[-1], photo[:, 0], photo[:, -1]))
        background = np.median(border, axis=0)

    dimensions = np.asarray(physical_hw[::-1], dtype=float)
    resized_wh = np.maximum(
        2, np.rint(dimensions * edge / dimensions.max()).astype(int)
    )
    offsets = (edge - resized_wh) // 2
    resized = cv2.resize(photo, tuple(resized_wh), interpolation=cv2.INTER_AREA)
    image = np.broadcast_to(background, (edge, edge, 3)).copy().astype(np.float32)
    left, top = map(int, offsets)
    width, height = map(int, resized_wh)
    image[top : top + height, left : left + width] = resized
    scale = resized_wh / np.asarray(photo.shape[1::-1])
    affine = np.column_stack((np.diag(scale), offsets + (scale - 1) / 2))
    return image, affine


def transform_points(points, affine):
    points = np.asarray(points, dtype=np.float64)
    affine = np.asarray(affine, dtype=np.float64)

    if points.shape[-1] != 2 or affine.shape != (2, 3):
        raise ValueError("Point transforms require XY and a 2-by-3 affine matrix")

    return points @ affine[:, :2].T + affine[:, 2]


def inverse_frame_points(points, affine):
    affine = np.asarray(affine, dtype=np.float64)
    inverse = cv2.invertAffineTransform(affine)
    return transform_points(points, inverse)


def estimated_doc3d_envelope(photo):
    """Estimate an encoded-RGB bright envelope, without claiming physical albedo."""
    photo = as_float_image(photo, copy=False)
    envelope = cv2.dilate(photo, np.ones((41, 41), dtype=np.uint8))
    envelope = cv2.GaussianBlur(envelope, (0, 0), 8)
    return np.clip(envelope, 0.1, 1).astype(np.float32)


def replace_page_appearance(photo, visible, material_uv, texture, illumination):
    """Change foreground appearance only; source geometry remains unchanged."""
    photo = as_float_image(photo, copy=False)
    visible = np.asarray(visible, dtype=bool)
    material_uv = np.asarray(material_uv, dtype=np.float32)
    illumination = as_float_image(illumination, copy=False)

    if (
        visible.shape != photo.shape[:2]
        or material_uv.shape != (*photo.shape[:2], 2)
        or illumination.shape != photo.shape
        or not np.isfinite(material_uv[visible]).all()
    ):
        raise ValueError("Counterfactual appearance needs aligned visible UV support")

    printed = sample_texture(texture, material_uv)
    changed = photo.copy()
    composed = (0.75 * printed + 0.25 * illumination) * illumination
    changed[visible] = composed[visible]
    return np.clip(changed, 0, 1).astype(np.float32)


def canonical_training_target(xy, xyz, edge, grid_hw=(89, 61)):
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    origin = int(np.argmin(corners.sum(axis=-1)))
    canonical = np.rot90(xy, origin)
    width, height = material_dimensions(np.rot90(xyz, origin))
    v, u = np.meshgrid(
        np.linspace(0, canonical.shape[0] - 1, grid_hw[0]),
        np.linspace(0, canonical.shape[1] - 1, grid_hw[1]),
        indexing="ij",
    )
    sampled, supported = bilinear_samples(canonical, np.stack((u, v), axis=-1))

    if not supported.all() or min(width, height) <= 0:
        raise ValueError("Counterfactual targets need a complete material chart")

    unit = ((sampled + 0.5) / edge).astype(np.float32).transpose(2, 0, 1)
    return unit, float(np.log(width / height))


class CounterfactualPairs:
    """Use train-only assets; random streams separate pose from appearance."""

    def __init__(self, pages, *, edge=640, seed=10403, grid_hw=(89, 61)):
        if not pages.entries or any(
            entry["split"] != "train" for entry in pages.entries
        ):
            raise ValueError("Appearance interventions accept only the training split")

        if {entry["source_dataset"] for entry in pages.entries} != {
            "doc3d",
            "uvdoc-raw",
        }:
            raise ValueError("Counterfactual training uses only Doc3D and UVDoc")

        if any("native_rgb_hw" not in entry for entry in pages.entries):
            raise ValueError("Recorded native frame proportions are required")

        self.pages = pages
        self.edge = edge
        self.seed = seed
        self.grid_hw = grid_hw
        self.doc3d_envelopes = {}

    def rng(self, index, step, stream):
        return np.random.default_rng(
            np.random.SeedSequence([self.seed, int(index), int(step), int(stream)])
        )

    def natural_and_illumination(self, index, step):
        sample = self.pages.samples[index]
        entry = self.pages.entries[index]

        if entry["source_dataset"] == "doc3d":
            natural = sample["rgb"].astype(np.float32) / 255

            if index not in self.doc3d_envelopes:
                self.doc3d_envelopes[index] = estimated_doc3d_envelope(natural).astype(
                    np.float16
                )

            illumination = self.doc3d_envelopes[index].astype(np.float32)
            return natural, illumination

        blank = sample["blank"].astype(np.float32) / 255
        rng = self.rng(index, step, 0)
        texture = self.pages.texture_pixels[
            int(rng.integers(len(self.pages.texture_pixels)))
        ]
        natural = replace_page_appearance(
            blank, sample["visible"], sample["material_uv"], texture, blank
        )
        return natural, blank

    def pair(self, index, step, *, intervene):
        sample = self.pages.samples[index]
        entry = self.pages.entries[index]
        natural, illumination = self.natural_and_illumination(index, step)
        border = np.concatenate(
            (natural[0], natural[-1], natural[:, 0], natural[:, -1])
        )
        background = np.median(border, axis=0)
        pose_rng = self.rng(index, step, 1)
        turns = int(pose_rng.integers(4))
        scale = float(pose_rng.uniform(0.72, 0.98))
        margin = (self.edge - 1) * (1 - scale) / 2
        translation = pose_rng.uniform(-0.6, 0.6, 2) * margin
        pose = np.column_stack(
            (
                np.eye(2) * scale,
                (self.edge - 1) * (1 - scale) / 2 + translation,
            )
        )
        images = []
        xy = None

        for variant in range(2):
            rng = self.rng(index, step, variant + 2)
            texture_index = int(rng.integers(len(self.pages.texture_pixels)))
            image = natural

            if intervene:
                image = replace_page_appearance(
                    natural,
                    sample["visible"],
                    sample["material_uv"],
                    self.pages.texture_pixels[texture_index],
                    illumination,
                )

            image, affine = analysis_frame(
                image,
                self.edge,
                physical_hw=tuple(entry["native_rgb_hw"]),
                background=background,
            )
            image = np.rot90(image, turns).copy()
            image = cv2.warpAffine(
                image,
                pose,
                (self.edge, self.edge),
                borderValue=tuple(map(float, background)),
            )
            gain = float(rng.uniform(0.7, 1.15))
            slope = rng.uniform(-0.15, 0.15, 2)
            coordinate = np.linspace(-0.5, 0.5, self.edge, dtype=np.float32)
            lighting = (
                gain + coordinate[None, :] * slope[0] + coordinate[:, None] * slope[1]
            )
            image = np.clip(image * lighting[..., None], 0, 1).astype(np.float32)
            images.append(image.transpose(2, 0, 1))

            if xy is None:
                xy = transform_points(sample["xy"], affine)

                for _ in range(turns):
                    xy = np.stack((xy[..., 1], self.edge - 1 - xy[..., 0]), axis=-1)

                xy = transform_points(xy, pose)

        target, log_aspect = canonical_training_target(
            xy, sample["xyz"], self.edge, self.grid_hw
        )
        return {
            "rgb": np.stack(images),
            "xy_unit": target,
            "log_aspect": log_aspect,
            "id": entry["id"],
            "source_dataset": entry["source_dataset"],
        }
