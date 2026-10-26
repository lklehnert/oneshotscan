"""Train-derived UV appearance and geometry-conditioned marker synthesis."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

from oneshotscan.geometry.camera import Camera
from oneshotscan.markers.coded_synthesis import overlay_reference_codes
from oneshotscan.data.io import (
    load_sample,
    read_manifest,
    read_rgb,
    save_sample,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.grid import resize_points
from oneshotscan.markers.marker_graph import uv_paper_mask
from oneshotscan.geometry.render import Mesh, rasterize, sample_texture
from oneshotscan.geometry.resample import as_float_image, bilinear_samples


TILE_SIZE = 32
PROFILE = "train-derived-uvdoc-tile-v1"
HIERARCHICAL_PROFILE = "train-derived-uvdoc-hierarchical-v1"
ANCHOR_DIAMETER_RATIO = 2.5


def _safe_capture_ids(entries: list[dict]) -> None:
    if any(not re.fullmatch(r"\d{2}_\d{5}_[1-9]\d*", entry["id"]) for entry in entries):
        raise ValueError("Unsafe UVDoc capture identifier")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_uvdoc_appearance(
    manifest_path: str | Path,
    raw_directory: str | Path,
    output_path: str | Path,
    *,
    capture_count: int = 16,
    patches_per_capture: int = 64,
) -> dict:
    """Estimate a material-space dot tile from training UV pixels only."""
    manifest = Path(manifest_path)
    entries = read_manifest(manifest)
    training = [entry for entry in entries if entry["split"] == "train"]
    output = Path(output_path)

    if (
        not training
        or any(entry["source_dataset"] != "uvdoc-raw" for entry in training)
        or min(capture_count, patches_per_capture) < 1
        or capture_count > 64
        or patches_per_capture > 256
    ):
        raise ValueError("Appearance fitting requires bounded UVDoc raw training data")

    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Appearance fitting needs a new artifact path")

    _safe_capture_ids(training)

    indices = np.linspace(
        0, len(training) - 1, min(capture_count, len(training)), dtype=int
    )
    axis = (np.arange(TILE_SIZE, dtype=float) - TILE_SIZE / 2) / TILE_SIZE
    row, column = np.meshgrid(axis, axis, indexing="ij")
    offsets = np.stack((column, row), axis=-1)
    nominal_row, nominal_column = np.meshgrid(
        np.arange(3, 86), np.arange(3, 58), indexing="ij"
    )
    nominal = np.stack((nominal_column, nominal_row), axis=-1).reshape(-1, 2)
    selected = np.linspace(0, len(nominal) - 1, patches_per_capture, dtype=int)
    coordinates = nominal[selected, None, None] + offsets
    patches = []
    backgrounds = []
    ancestry = []

    for index in indices:
        entry = training[index]
        sample = load_sample(manifest.parent / entry["path"])
        uv_path = Path(raw_directory) / "samples/uv" / (entry["id"] + ".png")
        image = read_rgb(uv_path)
        annotation = manifest.parent / "dense_annotations" / (entry["id"] + ".npz")

        if (
            sample.metadata["geometry_id"] != entry["geometry_id"]
            or sample.metadata["source_dataset"] != "uvdoc-raw"
        ):
            raise ValueError(
                "Appearance training provenance disagrees with the manifest"
            )

        with np.load(annotation, allow_pickle=False) as arrays:
            grid = resize_points(arrays["xy"], sample.image.shape[:2], image.shape[:2])

        native, material_inside = bilinear_samples(grid, coordinates.reshape(-1, 2))
        values, image_inside = bilinear_samples(image, native)
        values = values.reshape(patches_per_capture, TILE_SIZE, TILE_SIZE, 3)
        inside = (material_inside & image_inside).reshape(patches_per_capture, -1)
        patches.extend(values[inside.all(axis=-1)])
        mask = uv_paper_mask(image)

        if (~mask).any():
            backgrounds.append(np.median(image[~mask], axis=0))

        ancestry.append(
            {
                "id": entry["id"],
                "geometry_id": entry["geometry_id"],
                "split": "train",
                "uv_sha256": _sha256(uv_path),
                "annotation_sha256": _sha256(annotation),
            }
        )

    if not patches or not backgrounds:
        raise ValueError("Training captures provide no valid UV appearance samples")

    tile = np.median(np.asarray(patches, dtype=np.float32), axis=0)
    background = np.median(np.asarray(backgrounds, dtype=np.float32), axis=0)
    receipt = {
        "profile": PROFILE,
        "parent_manifest_sha256": _sha256(manifest),
        "source_dataset": "uvdoc-raw",
        "fit_split": "train",
        "tile_size": TILE_SIZE,
        "patches": len(patches),
        "training_captures": ancestry,
        "renderer_source_sha256": _sha256(Path(__file__)),
        "scope": "median real training-dot appearance; virtual UV exposure synthesis",
    }
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("xb") as destination:
        np.savez_compressed(
            destination,
            tile=tile,
            background=background,
            receipt=np.array(json.dumps(receipt, allow_nan=False)),
        )

    write_json(
        output.with_suffix(".json"), {**receipt, "artifact_sha256": _sha256(output)}
    )
    return receipt


def load_appearance(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as arrays:
        tile = arrays["tile"].copy()
        background = arrays["background"].copy()
        receipt = json.loads(str(arrays["receipt"].item()))

    if (
        receipt.get("fit_split") != "train"
        or receipt.get("source_dataset") != "uvdoc-raw"
    ):
        raise ValueError(
            "Virtual UV appearance must originate from UVDoc training pixels"
        )

    if (
        tile.shape != (TILE_SIZE, TILE_SIZE, 3)
        or background.shape != (3,)
        or not np.isfinite(tile).all()
        or not np.isfinite(background).all()
        or np.any((tile < 0) | (tile > 1))
        or np.any((background < 0) | (background > 1))
        or not receipt.get("training_captures")
        or any(
            record.get("split") != "train" for record in receipt["training_captures"]
        )
    ):
        raise ValueError("Invalid or non-training UV appearance artifact")

    return tile, background, receipt


def _material_texture(
    tile: np.ndarray, *, hierarchical_anchors: bool = False
) -> np.ndarray:
    tile = as_float_image(tile)

    if tile.shape != (TILE_SIZE, TILE_SIZE, 3):
        raise ValueError("UV appearance must be a 32x32 RGB material tile")

    rows = np.arange(88 * TILE_SIZE + 1)
    columns = np.arange(60 * TILE_SIZE + 1)
    texture = tile[
        ((rows[:, None] + TILE_SIZE // 2) % TILE_SIZE),
        ((columns[None] + TILE_SIZE // 2) % TILE_SIZE),
    ].copy()
    # Published boundary coordinates lie on the page contour, not on dot centers.
    # Keep the virtual boundary free of dots rather than treating those labels
    # as measured physical marks.
    boundary = (
        (rows[:, None] < TILE_SIZE // 2)
        | (rows[:, None] > 88 * TILE_SIZE - TILE_SIZE // 2)
        | (columns[None] < TILE_SIZE // 2)
        | (columns[None] > 60 * TILE_SIZE - TILE_SIZE // 2)
    )
    texture[boundary] = tile[0, 0]

    if hierarchical_anchors:
        axis = np.arange(TILE_SIZE, dtype=np.float32) - TILE_SIZE / 2
        offset_y, offset_x = np.meshgrid(axis, axis, indexing="ij")
        enlarged = cv2.remap(
            tile,
            TILE_SIZE / 2 + offset_x / ANCHOR_DIAMETER_RATIO,
            TILE_SIZE / 2 + offset_y / ANCHOR_DIAMETER_RATIO,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        for row in range(4, 85, 10):
            for column in range(3, 58, 9):
                top = row * TILE_SIZE - TILE_SIZE // 2
                left = column * TILE_SIZE - TILE_SIZE // 2
                texture[top : top + TILE_SIZE, left : left + TILE_SIZE] = enlarged

    return texture


def render_virtual_uv(
    dense_xy: np.ndarray,
    image_hw: tuple[int, int],
    tile: np.ndarray,
    background: np.ndarray,
    *,
    illumination_rgb: np.ndarray | None = None,
    visibility_mask: np.ndarray | None = None,
    hierarchical_anchors: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rasterize a training-derived dot texture through an annotated UVDoc grid.

    Image-coordinate labels define only the synthesis warp. They are never an
    inference input. A supplied mask limits visibility; this renderer does not
    infer physical depth ordering for overlapping paper layers.
    """
    dense_xy = np.asarray(dense_xy, dtype=float)
    background = np.asarray(background, dtype=np.float32)

    if (
        dense_xy.shape != (89, 61, 2)
        or not np.isfinite(dense_xy).all()
        or len(image_hw) != 2
        or min(image_hw) < 32
        or max(image_hw) > 4096
        or background.shape != (3,)
        or not np.isfinite(background).all()
        or np.any((background < 0) | (background > 1))
        or not isinstance(hierarchical_anchors, bool)
    ):
        raise ValueError(
            "Virtual UV synthesis needs finite UVDoc geometry, RGB appearance "
            "and a boolean hierarchical profile"
        )

    if visibility_mask is not None and visibility_mask.shape != tuple(image_hw):
        raise ValueError("Virtual UV visibility dimensions disagree with the image")

    if illumination_rgb is not None:
        illumination_rgb = as_float_image(illumination_rgb)

        if illumination_rgb.shape != (*image_hw, 3):
            raise ValueError(
                "Illumination image dimensions disagree with the virtual exposure"
            )

    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    uv = np.stack((column / 60, row / 88), axis=-1).reshape(-1, 2)
    vertices = np.arange(89 * 61).reshape(89, 61)
    first = np.stack(
        (vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, :-1]), axis=-1
    ).reshape(-1, 3)
    second = np.stack(
        (vertices[1:, 1:], vertices[1:, :-1], vertices[:-1, 1:]), axis=-1
    ).reshape(-1, 3)
    triangles = np.concatenate((first, second))
    points = dense_xy.reshape(-1, 2)
    edge_a = points[triangles[:, 1]] - points[triangles[:, 0]]
    edge_b = points[triangles[:, 2]] - points[triangles[:, 0]]
    signed_area = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    nondegenerate = np.abs(signed_area) > 1e-8

    if not nondegenerate.any():
        raise ValueError("Virtual UV synthesis requires a nondegenerate page mesh")

    orientation = np.sign(np.median(signed_area[nondegenerate]))
    selected = signed_area * orientation > 1e-8
    mesh = Mesh(
        np.column_stack((points, np.ones(len(points)))),
        uv,
        triangles[selected],
    )
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), tuple(image_hw))
    raster = rasterize(mesh, camera)
    valid = raster.valid.copy()

    if visibility_mask is not None:
        valid &= visibility_mask.astype(bool)

    texture = sample_texture(
        _material_texture(tile, hierarchical_anchors=hierarchical_anchors), raster.uv
    )

    if illumination_rgb is not None and valid.any():
        intensity = cv2.GaussianBlur(illumination_rgb.mean(axis=-1), (0, 0), 4.0)
        denominator = max(float(np.median(intensity[valid])), 1e-4)
        gain = np.clip(intensity / denominator, 0.55, 1.2)
        texture *= gain[..., None]

    result = np.broadcast_to(background, (*image_hw, 3)).copy()
    result[valid] = np.clip(texture[valid], 0.0, 1.0)
    receipt = {
        "profile": HIERARCHICAL_PROFILE if hierarchical_anchors else PROFILE,
        "anchor_lattice_rows": list(range(4, 85, 10)) if hierarchical_anchors else [],
        "anchor_lattice_columns": list(range(3, 58, 9)) if hierarchical_anchors else [],
        "anchor_diameter_ratio": (
            ANCHOR_DIAMETER_RATIO if hierarchical_anchors else None
        ),
        "source_grid_shape": [89, 61],
        "rendered_triangles": int(selected.sum()),
        "discarded_inverted_or_degenerate_triangles": int((~selected).sum()),
        "visible_pixels": int(valid.sum()),
        "scope": "geometry-derived virtual exposure; not a real spectral capture",
        "visibility": "image-space mesh raster plus supplied mask; no depth-order claim",
    }
    return result.astype(np.float32), valid, receipt


def prepare_virtual_development(
    manifest_path: str | Path,
    raw_directory: str | Path,
    appearance_path: str | Path,
    output_directory: str | Path,
    *,
    split: str = "validation",
    hierarchical_anchors: bool = False,
) -> dict:
    """Render UVDoc-derived marker exposures without changing source RGB or labels."""
    if split not in {"train", "validation", "development"}:
        raise ValueError("Virtual synthesis is restricted to train/validation")

    if not isinstance(hierarchical_anchors, bool):
        raise ValueError("Virtual corpus needs a boolean hierarchical profile flag")

    manifest = Path(manifest_path)
    selected_splits = {"train", "validation"} if split == "development" else {split}
    entries = [
        entry for entry in read_manifest(manifest) if entry["split"] in selected_splits
    ]
    output = Path(output_directory)

    if not entries or any(entry["source_dataset"] != "uvdoc-raw" for entry in entries):
        raise ValueError(
            "Virtual development synthesis requires UVDoc raw train/validation"
        )

    if output.exists():
        raise FileExistsError(
            "Virtual development synthesis needs a fresh output directory"
        )

    _safe_capture_ids(entries)
    tile, background, appearance = load_appearance(appearance_path)
    train_ids = {record["geometry_id"] for record in appearance["training_captures"]}

    validation_ids = {
        entry["geometry_id"] for entry in entries if entry["split"] == "validation"
    }

    if train_ids & validation_ids:
        raise ValueError("UV appearance fitting leaked validation geometry")

    if appearance.get("parent_manifest_sha256") != _sha256(manifest):
        raise ValueError("Appearance must have the same UVDoc parent manifest")

    profile = HIERARCHICAL_PROFILE if hierarchical_anchors else PROFILE
    counts = Counter()

    for number, entry in enumerate(entries, start=1):
        identifier = entry["id"]
        sample = load_sample(manifest.parent / entry["path"])

        if (
            sample.metadata["geometry_id"] != entry["geometry_id"]
            or sample.metadata["source_dataset"] != entry["source_dataset"]
        ):
            raise ValueError(
                "Virtual development provenance disagrees with the manifest"
            )

        original = read_rgb(Path(raw_directory) / "samples/uv" / (identifier + ".png"))
        source = read_rgb(Path(raw_directory) / "samples/rgb" / (identifier + ".png"))
        annotation = manifest.parent / "dense_annotations" / (identifier + ".npz")

        with np.load(annotation, allow_pickle=False) as arrays:
            grid = resize_points(arrays["xy"], sample.image.shape[:2], source.shape[:2])

        virtual, valid, rendering = render_virtual_uv(
            grid,
            source.shape[:2],
            tile,
            background,
            illumination_rgb=source,
            visibility_mask=uv_paper_mask(original),
            hierarchical_anchors=hierarchical_anchors,
        )
        coded, changed, codes = overlay_reference_codes(
            virtual, grid, visibility_mask=valid
        )
        image = cv2.resize(
            coded, sample.image.shape[1::-1], interpolation=cv2.INTER_AREA
        )
        derived = replace(
            sample,
            image=np.clip(image, 0.0, 1.0).astype(np.float32),
            metadata={
                **sample.metadata,
                "marker_exposure": (
                    "virtual-uvdoc-hierarchical-tile-and-codes"
                    if hierarchical_anchors
                    else "virtual-uvdoc-material-tile-and-codes"
                ),
                "marker_derivation": {
                    "profile": profile,
                    "hierarchical_anchors": hierarchical_anchors,
                    "appearance_sha256": _sha256(Path(appearance_path)),
                    "parent_manifest_sha256": _sha256(manifest),
                    "parent_sample_sha256": _sha256(manifest.parent / entry["path"]),
                    "renderer_source_sha256": _sha256(Path(__file__)),
                    "scope": "entire marker channel synthesized from UVDoc geometry",
                    "source_rgb_pixels_changed": False,
                },
            },
        )
        save_sample(output / entry["path"], derived)
        write_rgb(output / "native/samples/uv" / (identifier + ".png"), coded)
        annotation_output = output / "dense_annotations" / (identifier + ".npz")
        annotation_output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(annotation, annotation_output)
        write_json(
            output / "rendering" / (identifier + ".json"),
            {"rendering": rendering, "codes": codes, "code_pixels": int(changed.sum())},
        )
        counts[sum(record["rendered"] for record in codes)] += 1

        if number % 20 == 0:
            print(
                f"Rendered {number}/{len(entries)} virtual development exposures",
                flush=True,
            )

    payload = {
        "schema_version": 1,
        "samples": entries,
        "parent_manifest_sha256": _sha256(manifest),
        "appearance_sha256": _sha256(Path(appearance_path)),
        "marker_channel": "fully virtual UVDoc-derived coded exposure",
        "derivation_profile": profile,
        "hierarchical_anchors": hierarchical_anchors,
        "renderer_source_sha256": _sha256(Path(__file__)),
    }
    write_json(output / "manifest.json", payload)
    read_manifest(output / "manifest.json")
    report = {
        "captures": len(entries),
        "split": split,
        "split_counts": dict(Counter(entry["split"] for entry in entries)),
        "profile": profile,
        "hierarchical_anchors": hierarchical_anchors,
        "codes_per_capture": dict(counts),
        "source_rgb_pixels_changed": False,
        "derived_manifest_sha256": _sha256(output / "manifest.json"),
        "appearance_sha256": _sha256(Path(appearance_path)),
        "source_dataset": "uvdoc-raw",
    }
    write_json(output / "preparation-report.json", report)
    return report
