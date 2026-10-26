"""Test-only marker derivation for the independently frozen UVDoc benchmark."""

from dataclasses import replace
import json
from pathlib import Path
import re
import shutil

import numpy as np

from oneshotscan.markers.benchmark_assets import (
    BENCHMARK_PROFILE,
    benchmark_plan,
    file_sha256,
    original_capture_id,
    verify_benchmark_freeze,
    verify_downloaded_members,
)
from oneshotscan.markers.coded_synthesis import overlay_reference_codes
from oneshotscan.data.io import (
    Sample,
    load_mat_array,
    read_manifest,
    read_rgb,
    save_sample,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.markers.input_encoding import prepare_detector_image
from oneshotscan.data.uvdoc import interior_lattice
from oneshotscan.markers.virtual_uv import load_appearance, render_virtual_uv


def derive_benchmark_sample(
    identifier: str,
    geometry: str,
    metadata: dict,
    source_rgb: np.ndarray,
    blank_rgb: np.ndarray,
    grid2d: np.ndarray,
    grid3d: np.ndarray,
    segmentation: np.ndarray,
    appearance_path: str | Path,
) -> tuple[Sample, np.ndarray, np.ndarray, dict]:
    """Render a separate marker exposure; never modify the document RGB."""
    source_hw = source_rgb.shape[:2]
    segmentation = np.asarray(segmentation)
    capture = original_capture_id(geometry)

    if (
        not re.fullmatch(r"\d{5}", identifier)
        or source_rgb.shape != blank_rgb.shape
        or source_rgb.ndim != 3
        or source_rgb.shape[-1] != 3
        or segmentation.shape != source_hw
        or grid2d.shape != (89, 61, 2)
        or grid3d.shape != (89, 61, 3)
        or not np.isfinite(grid2d).all()
        or not np.isfinite(grid3d).all()
        or not np.isfinite(segmentation).all()
        or not ((segmentation == 0) | (segmentation == 1)).all()
    ):
        raise ValueError("Unexpected native benchmark RGB, segmentation or grid layout")

    tile, background, _ = load_appearance(appearance_path)
    marker, visible_mask, rendering = render_virtual_uv(
        grid2d,
        source_hw,
        tile,
        background,
        visibility_mask=segmentation.astype(bool),
        illumination_rgb=blank_rgb,
        hierarchical_anchors=True,
    )
    marker, _, codes = overlay_reference_codes(
        marker, grid2d, visibility_mask=visible_mask
    )
    spec = GridSpec(9, 7)
    rows, columns = interior_lattice(spec)
    dense = resize_points(grid2d, source_hw, (512, 512))
    xy = dense[np.ix_(rows, columns)].reshape(-1, 2)
    visible = ((xy >= 0) & (xy <= 511)).all(axis=-1)
    session, capture_number, _ = capture.split("_")
    sample_metadata = {
        "geometry_id": f"uvdoc-raw-{session}-{capture_number}",
        "source_dataset": "uvdoc-benchmark",
        "mode": "material",
        "marker_input": True,
        "marker_channel": "fully virtual hierarchical UVDoc-derived coded exposure",
        "source_image_hw": list(source_hw),
        "source_grid_shape": [89, 61],
        "selected_rows": rows.tolist(),
        "selected_cols": columns.tolist(),
        "annotation_coordinate_convention": "zero-center; author already applied crop",
        "annotation_coordinate_order": "xy",
        "visibility_source": "finite in-frame labels; no hidden texture recovery",
        "capture_metadata": metadata,
        "benchmark_geometry": geometry,
        "benchmark_profile": BENCHMARK_PROFILE,
        "marker_derivation": rendering,
        "code_derivation": codes,
        "source_rgb_pixels_changed": False,
    }
    sample = Sample(
        spec,
        prepare_detector_image(marker, 512),
        prepare_detector_image(source_rgb, 512),
        xy,
        visible,
        sample_metadata,
        node_xyz=grid3d[np.ix_(rows, columns)].reshape(-1, 3),
    )
    annotations = {
        "xy": dense,
        "xyz": grid3d,
        "selected_rows": rows,
        "selected_columns": columns,
    }
    return sample, marker, visible_mask, annotations


def import_benchmark(
    freeze_path: str | Path,
    lock_path: str | Path,
    index_path: str | Path,
    raw_directory: str | Path,
    output_directory: str | Path,
    *,
    allow_test: bool = False,
) -> dict:
    if not allow_test:
        raise ValueError("Benchmark import requires explicit frozen-test opt-in")

    verify_benchmark_freeze(freeze_path, lock_path, index_path)
    plan = benchmark_plan(lock_path, index_path)
    raw = Path(raw_directory)
    output = Path(output_directory)

    if output.exists():
        raise FileExistsError("Benchmark derivation requires a fresh output directory")

    state = json.loads((raw / "download-state.json").read_text())

    if not state.get("complete") or state.get("freeze_sha256") != file_sha256(
        freeze_path
    ):
        raise ValueError(
            "Benchmark import requires the completed frozen-asset download"
        )

    verify_downloaded_members(plan, raw)
    appearance = Path(freeze_path).parent / "appearance.npz"
    entries = []
    observed_geometries = set()

    for identifier in plan["sample_ids"]:
        metadata_path = raw / "metadata_sample" / (identifier + ".json")
        sample_metadata = json.loads(metadata_path.read_text())
        geometry = sample_metadata.get("geom_name")

        if geometry not in plan["geometries"] or geometry in observed_geometries:
            raise ValueError("Benchmark samples must use all 50 locked geometries once")

        observed_geometries.add(geometry)
        geometry_path = raw / "metadata_geom" / (geometry + ".json")
        geometry_metadata = json.loads(geometry_path.read_text())

        if (
            geometry_metadata != plan["geometries"][geometry]
            or sample_metadata.get("sample_id") != identifier
        ):
            raise ValueError(
                "Benchmark sample/geometry metadata disagrees with the lock"
            )

        source_path = raw / "img" / (identifier + ".png")
        source = read_rgb(source_path)
        grid = load_mat_array(raw / "grid2d" / (geometry + ".mat"), "grid2d")
        xyz = load_mat_array(raw / "grid3d" / (geometry + ".mat"), "grid3d")
        segmentation = load_mat_array(raw / "seg" / (geometry + ".mat"), "seg")
        sample, marker, mask, annotations = derive_benchmark_sample(
            identifier,
            geometry,
            geometry_metadata,
            source,
            read_rgb(raw / "img_geom" / (geometry + ".png")),
            grid,
            xyz,
            segmentation,
            appearance,
        )
        sample = replace(
            sample,
            metadata={
                **sample.metadata,
                "freeze_sha256": file_sha256(freeze_path),
                "source_png_sha256": file_sha256(source_path),
                "appearance_sha256": file_sha256(appearance),
            },
        )
        relative = f"samples/{identifier}.npz"
        save_sample(output / relative, sample)
        annotation_path = output / "dense_annotations" / (identifier + ".npz")
        annotation_path.parent.mkdir(parents=True, exist_ok=True)

        with annotation_path.open("xb") as destination:
            np.savez_compressed(destination, **annotations)

        write_rgb(output / "native/samples/uv" / (identifier + ".png"), marker)
        rgb_destination = output / "native/samples/rgb" / (identifier + ".png")
        rgb_destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, rgb_destination)

        if file_sha256(source_path) != file_sha256(rgb_destination):
            raise ValueError("Original benchmark document PNG bytes changed")

        write_rgb(
            output / "rendering-masks" / (identifier + ".png"), mask.astype(float)
        )
        entries.append(
            {
                "id": identifier,
                "geometry_id": sample.metadata["geometry_id"],
                "source_dataset": "uvdoc-benchmark",
                "split": "test",
                "path": relative,
            }
        )
        print(f"Derived frozen benchmark exposure {identifier}", flush=True)

    write_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "samples": entries,
            "freeze_sha256": file_sha256(freeze_path),
            "benchmark_profile": BENCHMARK_PROFILE,
            "scope": "derived marker track; not unmodified official RGB benchmark",
        },
    )
    read_manifest(output / "manifest.json")
    report = {
        "samples": len(entries),
        "source_dataset": "uvdoc-benchmark",
        "split": "test only",
        "freeze_sha256": file_sha256(freeze_path),
        "manifest_sha256": file_sha256(output / "manifest.json"),
        "original_document_pngs_copied_byte_exactly": True,
        "geometry_used_for": "marker rendering and evaluation labels, not inference",
        "benchmark_profile": BENCHMARK_PROFILE,
    }
    write_json(output / "preparation-report.json", report)
    return report
