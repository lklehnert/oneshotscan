"""Versioned samples, geometry-disjoint manifests, and explicit MAT conventions."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.io import loadmat

from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.markers.synthetic import SyntheticSample

SCHEMA_VERSION = 1
TEST_ONLY_SOURCES = {"docunet", "warpdoc", "warpdoc-r", "uvdoc-benchmark"}


def read_rgb(path: str | Path) -> NDArray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def write_rgb(path: str | Path, image: NDArray) -> None:
    image = as_float_image(image)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(image * 255.0).astype(np.uint8)
    Image.fromarray(encoded).save(path)


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class Sample:
    spec: GridSpec
    image: NDArray
    source_rgb: NDArray
    xy: NDArray
    visible: NDArray
    metadata: dict
    texture: NDArray | None = None
    material_uv: NDArray | None = None
    node_xyz: NDArray | None = None
    crease_horizontal: NDArray | None = None
    crease_vertical: NDArray | None = None
    unshaded_rgb: NDArray | None = None

    def validate(self) -> None:
        image = as_float_image(self.image)
        source = as_float_image(self.source_rgb)

        if image.shape != source.shape or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Detection and source RGB planes must be co-registered")

        if self.xy.shape != (self.spec.count, 2) or self.visible.shape != (
            self.spec.count,
        ):
            raise ValueError("Grid labels do not match the declared grid shape")

        if not np.isfinite(self.xy[self.visible]).all():
            raise ValueError("Visible grid coordinates must be finite")

        if self.metadata.get("mode") not in {"material", "projected"}:
            raise ValueError("Samples must declare their acquisition mode")

        if not self.metadata.get("geometry_id"):
            raise ValueError(
                "Every sample needs a source geometry ID for split isolation"
            )

        if self.metadata.get("marker_input") is not True:
            raise ValueError(
                "Unmarked RGB photographs are not detector training examples"
            )

    @classmethod
    def from_synthetic(cls, value: SyntheticSample, spec: GridSpec) -> "Sample":
        metadata = {
            **value.metadata,
            "source_dataset": "synthetic-strip",
            "marker_input": True,
            "camera": value.camera.to_dict(),
        }

        if value.projector is not None:
            metadata["projector"] = value.projector.to_dict()
            metadata["projector_xy"] = value.projector_xy.tolist()

        return cls(
            spec,
            value.image,
            value.source_rgb,
            value.xy,
            value.visible,
            metadata,
            value.texture,
            value.material_uv,
            value.node_xyz,
            value.crease_horizontal,
            value.crease_vertical,
            value.unshaded_rgb,
        )


def save_sample(path: str | Path, sample: Sample, *, overwrite: bool = False) -> None:
    sample.validate()
    path = Path(path)

    if path.exists() and not overwrite:
        raise FileExistsError(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "schema_version": np.array(SCHEMA_VERSION, dtype=np.int64),
        "grid_shape": np.array([sample.spec.rows, sample.spec.cols]),
        "image": np.rint(as_float_image(sample.image) * 255.0).astype(np.uint8),
        "source_rgb": np.rint(as_float_image(sample.source_rgb) * 255.0).astype(
            np.uint8
        ),
        "xy": np.asarray(sample.xy, dtype=np.float32),
        "visible": np.asarray(sample.visible, dtype=bool),
        "metadata": np.array(json.dumps(sample.metadata, allow_nan=False)),
    }

    for name in (
        "texture",
        "material_uv",
        "node_xyz",
        "crease_horizontal",
        "crease_vertical",
        "unshaded_rgb",
    ):
        value = getattr(sample, name)

        if value is not None:
            if name in {"texture", "unshaded_rgb"}:
                value = np.rint(as_float_image(value) * 255.0).astype(np.uint8)

            arrays[name] = value

    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("wb") as destination:
        np.savez_compressed(destination, **arrays)

    temporary.replace(path)


def load_sample(path: str | Path) -> Sample:
    with np.load(path, allow_pickle=False) as arrays:
        if int(arrays["schema_version"]) != SCHEMA_VERSION:
            raise ValueError("Unsupported sample schema")

        spec = GridSpec(*(int(value) for value in arrays["grid_shape"]))
        optional = {}

        for name in (
            "texture",
            "material_uv",
            "node_xyz",
            "crease_horizontal",
            "crease_vertical",
            "unshaded_rgb",
        ):
            if name in arrays:
                optional[name] = arrays[name].copy()

        for name in ("texture", "unshaded_rgb"):
            if name in optional:
                optional[name] = as_float_image(optional[name])

        sample = Sample(
            spec,
            as_float_image(arrays["image"]),
            as_float_image(arrays["source_rgb"]),
            arrays["xy"].astype(np.float64),
            arrays["visible"].astype(bool),
            json.loads(str(arrays["metadata"].item())),
            **optional,
        )

    sample.validate()
    return sample


def read_manifest(path: str | Path, *, require_files: bool = True) -> list[dict]:
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))

    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema")

    entries = manifest.get("samples", [])
    geometry_splits: dict[str, str] = {}
    identifiers: set[str] = set()
    root = path.parent.resolve()

    for entry in entries:
        identifier = entry["id"]
        geometry = entry["geometry_id"]
        split = entry["split"]

        if not identifier or identifier in identifiers:
            raise ValueError("Sample IDs must be nonempty and unique")

        identifiers.add(identifier)

        if split not in {"train", "validation", "test"} or not geometry:
            raise ValueError("Invalid split or missing source geometry ID")

        if geometry in geometry_splits and geometry_splits[geometry] != split:
            raise ValueError(f"Geometry leakage across splits: {geometry}")

        geometry_splits[geometry] = split
        source = entry.get("source_dataset", "").lower()

        if source in TEST_ONLY_SOURCES and split != "test":
            raise ValueError(f"{source} is test-only and cannot influence training")

        candidate = (root / entry["path"]).resolve()

        if not candidate.is_relative_to(root):
            raise ValueError("Manifest paths must remain inside the dataset root")

        if require_files and not candidate.is_file():
            raise FileNotFoundError(candidate)

    return entries


def load_mat_array(path: str | Path, key: str) -> NDArray:
    try:
        array = loadmat(path)[key]
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as source:
            dataset = source[key]

            if "MATLAB_class" not in dataset.attrs:
                raise ValueError("HDF5 array lacks MATLAB dimension-order metadata")

            array = np.asarray(dataset)
            array = array.transpose(tuple(reversed(range(array.ndim))))

    return np.asarray(array)


def convert_annotation_coordinates(
    coordinates: NDArray,
    reference_hw: tuple[int, int],
    image_hw: tuple[int, int],
    *,
    convention: str,
    order: str = "xy",
) -> NDArray:
    coordinates = np.asarray(coordinates, dtype=float)

    if coordinates.shape[-1] != 2 or min(*reference_hw, *image_hw) <= 0:
        raise ValueError("Invalid coordinate shape or reference dimensions")

    if order not in {"xy", "yx"}:
        raise ValueError("Coordinate order must be explicit xy or yx")

    if order == "yx":
        coordinates = coordinates[..., ::-1]

    size_xy = np.array(reference_hw[::-1], dtype=float)

    if convention == "zero-center":
        pixel_centers = coordinates
    elif convention == "one-center":
        pixel_centers = coordinates - 1.0
    elif convention == "pixel-edge":
        pixel_centers = coordinates - 0.5
    elif convention == "normalized-endpoints":
        pixel_centers = coordinates * (size_xy - 1.0)
    elif convention == "normalized-edges":
        pixel_centers = coordinates * size_xy - 0.5
    else:
        raise ValueError("Unknown annotation coordinate convention")

    return resize_points(pixel_centers, reference_hw, image_hw)


def subsample_indexed_grid(
    coordinates: NDArray,
    target_spec: GridSpec,
) -> tuple[NDArray, NDArray, NDArray]:
    coordinates = np.asarray(coordinates)

    if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
        raise ValueError("Indexed annotations must have shape (rows, cols, 2)")

    source_rows, source_cols = coordinates.shape[:2]

    if (
        (source_rows - 1) % (target_spec.rows - 1)
        or (source_cols - 1) % (target_spec.cols - 1)
        or target_spec.rows > source_rows
        or target_spec.cols > source_cols
    ):
        raise ValueError("The target grid must select equally spaced existing markers")

    selected_rows = np.linspace(0, source_rows - 1, target_spec.rows).astype(int)
    selected_cols = np.linspace(0, source_cols - 1, target_spec.cols).astype(int)
    selected = coordinates[np.ix_(selected_rows, selected_cols)]
    return selected.reshape(-1, 2), selected_rows, selected_cols
