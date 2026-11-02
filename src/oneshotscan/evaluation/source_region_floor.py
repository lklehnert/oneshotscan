"""Annotation-only capacity test for an RGB-defined source-region mesh."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages, file_hash
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.source_regions import (
    TriangleTransfer,
    edge_coordinates,
    pixel_coordinates,
    source_overview,
    source_regions,
)


EXAMPLES = ("08_00010_1", "08_00018_1", "10_00041_1")


def annotation_region_map(photo, xy, *, region_size, image_edge=512):
    """Region selection sees RGB only; annotations subsequently assign UV values."""
    overview = source_overview(photo, image_edge=image_edge)
    regions = source_regions(overview, region_size=region_size)
    corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    canonical = np.rot90(xy, int(np.argmin(corners.sum(axis=-1))))
    material = unit_lattice(canonical.shape[:2])
    faces = GridSpec(*canonical.shape[:2]).triangles()
    reference = edge_coordinates(canonical, photo.shape[:2])
    forward = TriangleTransfer(reference.reshape(-1, 2), material.reshape(-1, 2), faces)
    labels, foreground = forward(regions.points, extrapolate=True)
    inverse = TriangleTransfer(labels, regions.points, regions.faces, reject_flips=True)
    queries = unit_lattice((177, 121))
    recovered, supported = inverse(queries)
    recovered = pixel_coordinates(recovered, photo.shape[:2])
    expected = sample_grid(canonical, queries)
    height, width = photo.shape[:2]
    supported &= np.isfinite(recovered).all(axis=-1)
    supported &= (recovered >= 0).all(axis=-1)
    supported &= recovered[..., 0] <= width - 1
    supported &= recovered[..., 1] <= height - 1
    errors = np.linalg.norm(recovered - expected, axis=-1)
    errors[~supported] = np.hypot(height, width)
    baseline = TriangleTransfer(
        material.reshape(-1, 2), reference.reshape(-1, 2), faces
    )
    baseline_values, baseline_support = baseline(queries)
    baseline_pixels = pixel_coordinates(baseline_values, photo.shape[:2])
    baseline_errors = np.linalg.norm(baseline_pixels - expected, axis=-1)
    baseline_errors[~baseline_support] = np.hypot(height, width)
    record = {
        "nodes": len(regions.points),
        "region_size_analysis_px": region_size,
        "analysis_hw": [image_edge, image_edge],
        "source_hw": list(photo.shape[:2]),
        "foreground_node_fraction": float(foreground.mean()),
        "retained_inverse_triangle_fraction": len(inverse.faces) / inverse.total_faces,
        "supported_scoring_fraction": float(supported.mean()),
        "source_px_all_sites": distribution(errors.ravel()),
        "annotation_triangle_baseline_source_px": distribution(baseline_errors.ravel()),
    }
    arrays = {
        "points": regions.points,
        "attributes": regions.attributes,
        "neighbors": regions.neighbors,
        "faces": regions.faces,
        "annotation_uv": labels,
        "foreground": foreground,
        "recovered_xy": recovered,
        "expected_xy": expected,
        "supported": supported,
        "errors_source_px": errors,
    }
    return record, arrays


def audit(manifest, rgb_root, output, *, region_sizes=(20, 10, 7), common_only=False):
    output = Path(output)

    if output.exists():
        raise FileExistsError(
            "Inspect an existing source-region diagnostic before rerun"
        )

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126 or len({entry["id"] for entry in pages.entries}) != 126:
        raise ValueError("The fixed 126-capture split is required")

    selected = [
        index
        for index, entry in enumerate(pages.entries)
        if not common_only or entry["id"] in EXAMPLES
    ]
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    sources = {
        name: file_hash(package / name)
        for name in ("geometry/source_regions.py", "evaluation/source_region_floor.py")
    }
    pooled = {str(size): [] for size in region_sizes}
    records = []
    started = time.monotonic()
    cv2.setNumThreads(2)

    with (output / "records.jsonl").open("x") as journal:
        for index in selected:
            entry = pages.entries[index]
            photo, _, xy, _ = native_validation_composition(
                pages, index, rgb_root, isotropic_augmentation=True
            )

            for size in region_sizes:
                record, arrays = annotation_region_map(photo, xy, region_size=size)
                record.update(
                    id=entry["id"],
                    input_rgb_sha256=hashlib.sha256(photo.tobytes()).hexdigest(),
                )
                pooled[str(size)].append(arrays["errors_source_px"].ravel())

                if entry["id"] in EXAMPLES:
                    archive = output / f"{entry['id']}-region{size}.npz"
                    np.savez_compressed(archive, **arrays)
                    record["arrays"] = {
                        "path": archive.name,
                        "sha256": file_hash(archive),
                    }

                records.append(record)
                journal.write(json.dumps(record, allow_nan=False) + "\n")
                journal.flush()
                print(json.dumps(record), flush=True)

    assert sources == {name: file_hash(package / name) for name in sources}
    report = {
        "schema": "oneshotscan-source-region-floor-v1",
        "scope": "annotation-assisted source-mesh transfer diagnostic",
        "qualifies_scanner_accuracy": False,
        "global_representation_error_lower_bound_established": False,
        "region_input_contract": "ordinary RGB only",
        "annotation_role": "UV labels at selected source nodes and post-transfer scores",
        "outside_training_label_extension": "nearest-triangle affine extension",
        "unsupported_scoring_sites": "native source-photo diagonal penalty",
        "coordinate_convention": "edge-normalized source axes; half-pixel centers",
        "manifest_sha256": file_hash(manifest),
        "source_sha256": sources,
        "captures": len(selected),
        "selected_ids": [pages.entries[index]["id"] for index in selected],
        "summary": {
            size: distribution(np.concatenate(values))
            for size, values in pooled.items()
        },
        "per_sample": records,
        "resources": {"wall_seconds": time.monotonic() - started},
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", path, file_hash(path))
    print("ANNOTATION_ONLY", json.dumps(report["summary"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--region-sizes", type=int, nargs="+", default=[20, 10, 7])
    parser.add_argument("--common-only", action="store_true")
    audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
