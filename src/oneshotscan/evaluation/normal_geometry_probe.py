"""Annotation-assisted feasibility screen for a fresh normal-first scanner.

This module is intentionally separate from scanner inference. Camera fitting,
page topology, normals and corners use labels here; results never qualify an
ordinary-RGB scanner.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_source_hw
from oneshotscan.data.rgb_data import RGBPages, file_hash, safe_path
from oneshotscan.evaluation.photo_geometry import distribution, sample_grid, unit_lattice
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.conformal_flatten import (
    flatten_surface,
    rectangle_gauge,
    structured_triangles,
)
from oneshotscan.geometry.grid import resize_points
from oneshotscan.geometry.normal_surface import (
    fit_label_camera,
    grid_edges,
    integrate_normals,
    surface_normals,
)
from oneshotscan.geometry.render import Mesh, rasterize


MANIFEST_SHA256 = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
COMMON_IDS = ("08_00010_1", "08_00018_1", "10_00041_1")
SCORE_HW = (177, 121)


def inverse_chart(chart, xy, triangles, output_hw=SCORE_HW):
    """Invert explicit mesh topology using the shared classical rasterizer."""
    chart_pixels = chart * (np.asarray(output_hw[::-1]) - 1)
    integer = np.rint(chart_pixels)
    numerical_roundoff = np.abs(chart_pixels - integer) < 1e-9
    chart_pixels = np.where(numerical_roundoff, integer, chart_pixels)
    mesh = Mesh(
        np.column_stack((chart_pixels, np.ones(len(chart)))), xy, triangles
    )
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), output_hw)
    raster = rasterize(mesh, camera)
    return raster.uv, raster.valid


def physical_oracle(xyz, xy, *, use_integrated_normals):
    camera = fit_label_camera(xyz.reshape(-1, 3), xy.reshape(-1, 2))
    camera_xyz = xyz @ camera.rotation.T + camera.translation
    edges = grid_edges(xyz.shape[:2])
    normals = surface_normals(camera_xyz)
    vertices = camera_xyz.reshape(-1, 3)
    integration = None

    if use_integrated_normals:
        vertices, integration = integrate_normals(
            xy.reshape(-1, 2), normals.reshape(-1, 3), edges, camera.intrinsics
        )

    height, width = xyz.shape[:2]
    corners = np.array([0, width - 1, height * width - 1, (height - 1) * width])
    triangles = structured_triangles((height, width))
    chart, flattening = flatten_surface(vertices, triangles, corners[[0, 2]])
    chart, gauge = rectangle_gauge(chart, corners)
    predicted, supported = inverse_chart(chart, xy.reshape(-1, 2), triangles)
    expected = sample_grid(xy, unit_lattice(SCORE_HW))
    error = np.linalg.norm(predicted - expected, axis=-1)
    return error, supported, chart, {
        "camera_reprojection_source_px": distribution(camera.reprojection_errors),
        "positive_depth_fraction": camera.positive_depth_fraction,
        "integration": integration,
        "flattening": flattening,
        "rectangle_gauge": gauge,
    }


def native_score_frame(xy, cache_hw, source_hw, index):
    """Reproduce only the fixed native protocol's label-frame transforms."""
    xy = resize_points(xy, cache_hw, source_hw)
    rng = np.random.default_rng(10000 + index)
    turns = int(rng.integers(4))
    height, width = source_hw

    for _ in range(turns):
        xy = np.stack((xy[..., 1], width - 1 - xy[..., 0]), axis=-1)
        height, width = width, height

    scale_x, scale_y = rng.uniform(0.65, 1.02, 2)
    xy = xy * [scale_x, scale_y]
    xy += [(width - 1) * (1 - scale_x) / 2, (height - 1) * (1 - scale_y) / 2]
    return xy, (height, width)


def screen(manifest, native_rgb_root, output, *, all_captures=False):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Normal feasibility screening requires a fresh output")

    if file_hash(manifest) != MANIFEST_SHA256:
        raise ValueError("Physical diagnostics require the fixed provenance manifest")

    started = time.monotonic()
    payload = json.loads(manifest.read_text())
    output.mkdir(parents=True)
    camera_records = []
    camera_errors = defaultdict(list)

    for entry in payload["samples"]:
        path = safe_path(manifest.parent, entry["path"])

        if file_hash(path) != entry["sha256"]:
            raise ValueError("Physical label file differs from its provenance hash")

        with np.load(path, allow_pickle=False) as arrays:
            xyz, xy = arrays["xyz"], arrays["xy"]

        key = entry["source_dataset"] + "/" + entry["split"]
        record = {"id": entry["id"], "group": key}

        try:
            fitted = fit_label_camera(xyz.reshape(-1, 3), xy.reshape(-1, 2))
            camera_errors[key].append(fitted.reprojection_errors)
            record.update(
                status="ok",
                intrinsics=fitted.intrinsics.tolist(),
                positive_depth_fraction=fitted.positive_depth_fraction,
                reprojection_cache_px=distribution(fitted.reprojection_errors),
                world_thickness_ratio=fitted.world_thickness_ratio,
            )
        except ValueError as error:
            record.update(status="unsupported", reason=str(error))

        camera_records.append(record)

    write_json(output / "camera-labels.json", camera_records)
    pages = RGBPages(manifest, "validation")
    records = []
    pooled = defaultdict(list)
    selected = [
        index
        for index, entry in enumerate(pages.entries)
        if all_captures or entry["id"] in COMMON_IDS
    ]

    for index in selected:
        entry, sample = pages.entries[index], pages.samples[index]
        source_hw = native_source_hw(pages, index, native_rgb_root)
        xy, score_hw = native_score_frame(
            sample["xy"], pages.input_hw, source_hw, index
        )
        diagonal = float(np.hypot(*score_hw))
        capture = {"id": entry["id"], "source_hw": list(score_hw), "variants": {}}

        for integrated in (False, True):
            name = "label_normals_and_camera" if integrated else "label_xyz"

            try:
                errors, supported, chart, details = physical_oracle(
                    sample["xyz"], xy, use_integrated_normals=integrated
                )
                errors = np.where(supported & np.isfinite(errors), errors, diagonal)
                record = {
                    "status": "ok",
                    "supported_fraction": float(supported.mean()),
                    "map_error_source_px_with_unsupported_penalties": distribution(
                        errors.ravel()
                    ),
                    **details,
                }
                np.savez_compressed(
                    output / f"{entry['id']}-{name}.npz",
                    errors_source_px=errors,
                    supported=supported,
                    predicted_chart=chart,
                )
            except ValueError as error:
                errors = np.full(SCORE_HW, diagonal)
                record = {"status": "rejected", "reason": str(error)}

            pooled[name].append(errors.ravel())
            capture["variants"][name] = record

        records.append(capture)
        write_json(output / "progress.json", {"completed": len(records)})

    report = {
        "scope": "annotation-assisted physical-representation feasibility; no RGB inference",
        "qualifies_rgb_only_scanner": False,
        "inference_labels_used_in_this_diagnostic": [
            "complete XYZ and XY grids", "surface topology", "four page corners",
            "camera fitted from XYZ/XY", "normals derived from XYZ",
        ],
        "manifest_sha256": file_hash(manifest),
        "source_hashes": {
            str(path): file_hash(path)
            for path in (
                Path(__file__),
                Path("src/oneshotscan/geometry/normal_surface.py"),
                Path("src/oneshotscan/geometry/conformal_flatten.py"),
                Path("src/oneshotscan/geometry/render.py"),
            )
        },
        "camera_label_samples": len(camera_records),
        "camera_label_groups": {
            key: distribution(np.concatenate(values))
            for key, values in camera_errors.items()
        },
        "camera_label_unsupported": [
            record for record in camera_records if record["status"] != "ok"
        ],
        "captures": len(records),
        "fixed_complete_126": len(records) == 126,
        "scoring_lattice_hw": list(SCORE_HW),
        "all_unsupported_points_penalized": True,
        "raster_roundoff_snap_tolerance_output_px": 1e-9,
        "summary": {
            name: distribution(np.concatenate(values)) for name, values in pooled.items()
        },
        "per_capture": records,
        "wall_seconds": time.monotonic() - started,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--native-rgb-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--all-captures", action="store_true")
    args = parser.parse_args()
    report = screen(**vars(args))
    print(json.dumps({"captures": report["captures"], "summary": report["summary"]}))


if __name__ == "__main__":
    main()
