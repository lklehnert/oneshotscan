"""Ordinary RGB training compositions from permitted UVDoc assets only."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from oneshotscan.geometry.camera import Camera
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.render import Mesh, rasterize, sample_texture
from oneshotscan.data.source_warps import augment_composition, validate_policy


SCHEMA = "oneshotscan-unmarked-rgb-data-v1"
INPUT_HW = (320, 320)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_path(root, relative):
    path = (root / relative).resolve()

    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Dataset paths must identify files inside their root")

    return path


def prepare_rgb_data(lighting_manifest, geometry_root, raw_root, output):
    """Use geometry for synthesis/labels; retain no marker image in the corpus."""
    lighting_manifest = Path(lighting_manifest)
    geometry_root, raw_root, output = map(Path, (geometry_root, raw_root, output))
    parent = json.loads(lighting_manifest.read_text())
    entries = parent["samples"]

    if (
        parent.get("source_dataset") != "uvdoc-raw"
        or {entry["split"] for entry in entries} != {"train", "validation"}
        or any(entry["source_dataset"] != "uvdoc-raw" for entry in entries)
    ):
        raise ValueError("RGB preparation requires UVDoc train/validation assets")

    geometry_ids = {split: set() for split in ("train", "validation")}
    texture_families = {split: set() for split in geometry_ids}

    for entry in entries:
        geometry_ids[entry["split"]].add(entry["geometry_id"])

    for texture in parent["textures"]:
        texture_families[texture["split"]].add(texture["family"])

    if (
        geometry_ids["train"] & geometry_ids["validation"]
        or texture_families["train"] & texture_families["validation"]
    ):
        raise ValueError("Geometry and texture families must be split-disjoint")

    if output.exists() or output.is_symlink():
        raise FileExistsError("RGB preparation requires a fresh output directory")

    textures = []

    for texture in parent["textures"]:
        path = safe_path(lighting_manifest.parent, texture["path"])

        if file_hash(path) != texture["sha256"]:
            raise ValueError("UVDoc texture differs from its recorded hash")

        textures.append({**texture, "path": str(path)})

    output.mkdir(parents=True)
    spec = GridSpec(89, 61)
    records = []

    for number, entry in enumerate(entries, start=1):
        identifier = entry["id"]

        if Path(identifier).name != identifier:
            raise ValueError("Capture identifiers must be plain filenames")

        annotation = safe_path(geometry_root, f"dense_annotations/{identifier}.npz")
        source = safe_path(raw_root, f"samples/rgb/{identifier}.png")
        source_rgb = read_rgb(source)
        blank = cv2.resize(source_rgb, INPUT_HW[::-1], interpolation=cv2.INTER_AREA)

        with np.load(annotation, allow_pickle=False) as arrays:
            xy, xyz = arrays["xy"].copy(), arrays["xyz"].copy()

        # Annotations use integer pixel centers in the stored 512-square frame.
        xy = (xy + 0.5) * np.asarray(INPUT_HW[::-1]) / 512 - 0.5
        mesh = Mesh(
            np.column_stack((xy.reshape(-1, 2), np.ones(spec.count))),
            spec.uv(),
            spec.triangles(),
        )
        camera = Camera(np.eye(3), np.eye(3), np.zeros(3), INPUT_HW)
        raster = rasterize(mesh, camera)
        relative = f"samples/{identifier}.npz"
        destination = output / relative
        destination.parent.mkdir(exist_ok=True)
        np.savez_compressed(
            destination,
            blank=np.rint(np.clip(blank, 0, 1) * 255).astype(np.uint8),
            material_uv=raster.uv,
            visible=raster.valid,
            xy=xy.astype(np.float32),
            xyz=xyz.astype(np.float32),
        )
        records.append(
            {
                "id": identifier,
                "geometry_id": entry["geometry_id"],
                "source_dataset": "uvdoc-raw",
                "split": entry["split"],
                "path": relative,
                "sha256": file_hash(destination),
                "source_rgb_sha256": file_hash(source),
                "annotation_sha256": file_hash(annotation),
            }
        )

        if number % 25 == 0:
            print(f"Prepared ordinary RGB geometry {number}/{len(entries)}", flush=True)

    result = {
        "schema": SCHEMA,
        "input_hw": list(INPUT_HW),
        "parent_manifest_sha256": file_hash(lighting_manifest),
        "training_sources": ["uvdoc-raw"],
        "samples": records,
        "textures": textures,
        "inference_image": "ordinary RGB; no UV exposure, dots or coded references",
        "annotation_role": "synthesis and supervision only",
        "source_sha256": file_hash(__file__),
    }
    write_json(output / "manifest.json", result)
    return {
        "samples": len(records),
        "manifest_sha256": file_hash(output / "manifest.json"),
    }


def load_rgb_manifest(manifest):
    """Validate development-source declarations and mesh/capture isolation."""
    payload = json.loads(Path(manifest).read_text())
    entries = payload.get("samples", [])
    sources = {entry.get("source_dataset") for entry in entries}

    if (
        payload.get("schema") != SCHEMA
        or not entries
        or not sources <= {"doc3d", "uvdoc", "uvdoc-raw"}
        or set(payload.get("training_sources", [])) != sources
    ):
        raise ValueError("RGB development requires declared Doc3D/UVDoc sources")

    identifiers, geometries = set(), {}

    for entry in entries:
        identifier, geometry = entry["id"], entry["geometry_id"]
        split = entry["split"]

        if (
            not identifier
            or Path(identifier).name != identifier
            or identifier in {".", ".."}
            or identifier in identifiers
            or not geometry
            or split not in {"train", "validation"}
            or (geometry in geometries and geometries[geometry] != split)
        ):
            raise ValueError(
                "RGB development needs unique IDs and disjoint geometry splits"
            )

        identifiers.add(identifier)
        geometries[geometry] = split

    families = {}

    for texture in payload.get("textures", []):
        family, split = texture["family"], texture["split"]

        if split not in {"train", "validation"} or (
            family in families and families[family] != split
        ):
            raise ValueError("RGB texture families must remain split-disjoint")

        families[family] = split

    return payload


def validate_composition_frame(sample, source_dataset, input_hw):
    """Reject stale pixel fields before allocating training or validation batches."""
    pixel_key = "rgb" if source_dataset == "doc3d" else "blank"
    expected_shapes = {
        pixel_key: (*input_hw, 3),
        "visible": input_hw,
    }

    if "material_uv" in sample:
        expected_shapes["material_uv"] = (*input_hw, 2)

    for key, shape in expected_shapes.items():
        if key not in sample or sample[key].shape != shape:
            raise ValueError(
                f"Prepared RGB field {key} does not match the declared image frame"
            )


class RGBPages(Dataset):
    """Use native Doc3D RGB or compose text on captured UVDoc blank RGB."""

    def __init__(self, manifest, split, *, seed=101, source_warp="none"):
        validate_policy(source_warp, split)
        self.source_warp = source_warp

        if split not in {"train", "validation"}:
            raise ValueError("RGB model development accepts train/validation only")

        self.manifest = Path(manifest)
        payload = load_rgb_manifest(self.manifest)
        self.input_hw = tuple(payload.get("input_hw", INPUT_HW))

        if (
            len(self.input_hw) != 2
            or self.input_hw[0] != self.input_hw[1]
            or any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 32 <= value <= 1024
                for value in self.input_hw
            )
        ):
            raise ValueError(
                "RGB composition cache needs a square 32..1024 pixel frame"
            )

        self.entries = [
            entry for entry in payload["samples"] if entry["split"] == split
        ]
        self.textures = [
            entry for entry in payload["textures"] if entry["split"] == split
        ]
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.samples = []
        self.texture_pixels = []

        for entry in self.entries:
            path = safe_path(self.manifest.parent, entry["path"])

            if file_hash(path) != entry["sha256"]:
                raise ValueError("Prepared RGB geometry has changed")

            with np.load(path, allow_pickle=False) as arrays:
                sample = {key: arrays[key].copy() for key in arrays.files}

            validate_composition_frame(sample, entry["source_dataset"], self.input_hw)
            self.samples.append(sample)

        for entry in self.textures:
            path = Path(entry["path"])

            if file_hash(path) != entry["sha256"]:
                raise ValueError("UVDoc texture has changed")

            self.texture_pixels.append(read_rgb(path))

        needs_textures = any(
            entry["source_dataset"] != "doc3d" for entry in self.entries
        )

        if not self.samples or (needs_textures and not self.texture_pixels):
            raise ValueError(
                "RGB development needs geometry and UVDoc composition textures"
            )

    def __len__(self):
        return len(self.entries)

    def composition(
        self,
        index,
        *,
        intrinsics=None,
        return_reference=False,
        return_geometry=False,
        isotropic_augmentation=False,
    ):
        """Compose RGB and optionally transform a known source-pixel calibration.

        Calibration follows the same quarter-turn and affine image operations.
        It does not depend on the page annotation or the selected texture.
        Existing training callers receive the original image/mask/xy tuple.
        Optional reference fields describe the known UVDoc RGB composition for
        scoring after inference. Native Doc3D images have no such reference.
        """
        if self.source_warp != "none" and (return_reference or intrinsics is not None):
            raise ValueError(
                "Source-image warp training does not expose reference or camera inputs"
            )

        sample = self.samples[index]
        rng = (
            self.rng if self.split == "train" else np.random.default_rng(10000 + index)
        )
        visible = sample["visible"]
        reference = None
        geometry = None

        if return_geometry:
            material = sample.get("material_uv")

            if material is None:
                spec = GridSpec(*sample["xy"].shape[:2])
                mesh = Mesh(
                    np.column_stack((sample["xy"].reshape(-1, 2), np.ones(spec.count))),
                    spec.uv(),
                    spec.triangles(),
                )
                camera = Camera(np.eye(3), np.eye(3), np.zeros(3), self.input_hw)
                material = rasterize(mesh, camera).uv

            geometry = {
                "material_uv": np.nan_to_num(material, nan=0).astype(np.float32),
                "support": visible.astype(np.float32),
            }

        if self.entries[index]["source_dataset"] == "doc3d":
            blank = sample["rgb"].astype(np.float32) / 255
            image = blank.copy()
        else:
            texture_index = (
                int(rng.integers(len(self.texture_pixels)))
                if self.split == "train"
                else index % len(self.texture_pixels)
            )
            texture = sample_texture(
                self.texture_pixels[texture_index], sample["material_uv"]
            )
            blank = sample["blank"].astype(np.float32) / 255
            image = blank.copy()
            image[visible] = (0.75 * texture[visible] + 0.25 * blank[visible]) * blank[
                visible
            ]

            if return_reference:
                reference = {
                    "target_rgb": 0.97 * (0.75 * texture + 0.25 * blank),
                    "illumination_rgb": blank.copy(),
                    "support": (
                        visible
                        & (blank.min(axis=-1) > 0.03)
                        & (blank.max(axis=-1) < 0.995)
                    ).astype(np.float32),
                }

        xy = sample["xy"].copy()
        mask = visible.astype(np.float32)

        # All orientations and frame aspect ratios occur in both splits. Held-out
        # exposure draws are fixed and never share a texture family with training.
        turns = int(rng.integers(4))
        calibration = None

        if intrinsics is not None:
            from oneshotscan.geometry.calibration import rotate_intrinsics

            calibration, _ = rotate_intrinsics(intrinsics, self.input_hw, turns)

        image = np.rot90(image, turns).copy()
        mask = np.rot90(mask, turns).copy()

        if reference is not None:
            reference = {
                name: np.rot90(value, turns).copy() for name, value in reference.items()
            }

        if geometry is not None:
            geometry = {
                name: np.rot90(value, turns).copy() for name, value in geometry.items()
            }

        height, width = self.input_hw

        for _ in range(turns):
            xy = np.stack((xy[..., 1], width - 1 - xy[..., 0]), axis=-1)
            height, width = width, height

        scale_x, scale_y = rng.uniform(0.65, 1.02, 2)

        if isotropic_augmentation:
            scale_x = scale_y = float(np.sqrt(scale_x * scale_y))

        transform = np.array(
            [
                [scale_x, 0, (width - 1) * (1 - scale_x) / 2],
                [0, scale_y, (height - 1) * (1 - scale_y) / 2],
            ],
            dtype=np.float32,
        )
        background = (
            np.median(blank[~visible], axis=0) if (~visible).any() else np.ones(3) * 0.2
        )
        image = cv2.warpAffine(
            image,
            transform,
            self.input_hw[::-1],
            borderValue=tuple(map(float, background)),
        )
        mask = cv2.warpAffine(mask, transform, self.input_hw[::-1])
        xy = xy @ transform[:, :2].T + transform[:, 2]
        gain = rng.uniform(0.7, 1.15)
        image = np.clip(image * gain, 0, 1).astype(np.float32)

        if reference is not None:
            reference = {
                name: cv2.warpAffine(value, transform, self.input_hw[::-1])
                for name, value in reference.items()
            }
            reference["illumination_rgb"] *= gain
            reference["support"] = (reference["support"] >= 1.0 - 1e-6) & (
                image.max(axis=-1) < 0.995
            )
            reference["scope"] = (
                "known encoded-RGB composition; physical albedo unavailable"
            )

        if geometry is not None:
            geometry = {
                name: cv2.warpAffine(value, transform, self.input_hw[::-1])
                for name, value in geometry.items()
            }
            geometry["support"] = geometry["support"] >= 1.0 - 1e-6

        if self.source_warp != "none" and rng.random() < 0.75:
            image, mask, xy, geometry = augment_composition(
                image, mask, xy, geometry, rng, self.source_warp
            )

        result = (image, mask, xy)

        if calibration is not None:
            affine = np.vstack((transform, [0, 0, 1]))
            result += (affine @ calibration,)

        if return_reference:
            result += (reference,)

        if return_geometry:
            result += (geometry,)

        return result

    def __getitem__(self, index):
        import torch

        image, mask, xy = self.composition(index)
        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1).copy()),
            "mask": torch.from_numpy(mask[None]),
            "xy": torch.from_numpy(xy),
            "id": self.entries[index]["id"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lighting-manifest", required=True)
    parser.add_argument("--geometry-root", required=True)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    print(json.dumps(prepare_rgb_data(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
