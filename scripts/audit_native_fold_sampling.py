"""Measure expected and realized fold-query density on all native captures."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.roi_sampling import sampling_region_metrics
from oneshotscan.geometry.camera import Camera
from oneshotscan.geometry.compact_grid import transform_points
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.render import Mesh, rasterize
from oneshotscan.roi.folds import project_fold_angles
from oneshotscan.roi.model import load_roi_checkpoint, predict_roi
from oneshotscan.roi.sampling import sample_image_queries


def projected_fold_region(photo_xy, xyz, prepared):
    """Rasterize scoring annotations only after the RGB prediction is available."""
    height, width = prepared.mask.shape
    unit_xy = transform_points(photo_xy, np.linalg.inv(prepared.unit_to_photo))
    pixel_xy = unit_xy * np.asarray([width - 1, height - 1])
    spec = GridSpec(*photo_xy.shape[:2])
    vertices = np.column_stack((pixel_xy.reshape(-1, 2), np.ones(spec.count)))
    mesh = Mesh(vertices, spec.uv(), spec.triangles())
    camera = Camera(np.eye(3), np.eye(3), np.zeros(3), (height, width))
    labels = rasterize(mesh, camera)
    material_uv = np.where(labels.valid[..., None], labels.uv, 0)
    angles = project_fold_angles(xyz, material_uv, labels.valid)
    return angles >= np.deg2rad(10), labels.valid


def enrichment_summary(records):
    result = {}

    for region in ("fold_normal_turn_ge10deg", "boundary_band"):
        rows = [
            item[region]
            for item in records
            if item["status"] == "ok" and item[region]["foreground_area_fraction"] > 0
        ]
        result[region] = {"captures_with_region": len(rows)}

        for key in (
            "foreground_area_fraction",
            "expected_enrichment_over_uniform",
            "observed_enrichment_over_uniform",
        ):
            result[region][key + "_median"] = (
                float(np.median([row[key] for row in rows])) if rows else None
            )

    return result


def audit(manifest, boundary, roi, native_rgb_root, output, *, query_count=4096):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Sampling audits require a fresh output directory")

    if type(query_count) is not int or not 64 <= query_count <= 65536:
        raise ValueError("Sampling audits require 64 to 65536 interior queries")

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126:
        raise ValueError("The native protocol requires all 126 fixed captures")

    boundary_model, _ = load_boundary_checkpoint(boundary)
    roi_model, metadata = load_roi_checkpoint(roi)
    sources = set(metadata.get("training_sources", []))

    if not sources or not sources <= {"doc3d", "uvdoc", "uvdoc-raw"}:
        raise ValueError("The ROI asset must have Doc3D/UVDoc-only provenance")

    output.mkdir(parents=True)
    records = []

    for index, entry in enumerate(pages.entries):
        photo, _, annotation_xy, receipt = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        record = {"id": entry["id"], "source_receipt": receipt}

        try:
            boundary_prediction = predict_boundary(boundary_model, photo)
            predicted = predict_roi(roi_model, photo, boundary_prediction)
            prepared = predicted["foreground"]
            heatmap = predicted["foreground_heatmap"]
            queries = sample_image_queries(
                heatmap,
                prepared.mask,
                query_count,
                generator=torch.Generator().manual_seed(131),
            )[0].numpy()
            fold_region, reference_support = projected_fold_region(
                annotation_xy, pages.samples[index]["xyz"], prepared
            )
            boundary_band = prepared.mask & ~cv2.erode(
                prepared.mask.astype(np.uint8), np.ones((13, 13), dtype=np.uint8)
            ).astype(bool)
            record.update(
                status="ok",
                foreground_heatmap_outside_zero=bool(
                    (heatmap[~prepared.mask] == 0).all()
                ),
                foreground_heatmap_inside_positive=bool(
                    (heatmap[prepared.mask] > 0).all()
                ),
                reference_support_fraction_in_predicted_foreground=float(
                    reference_support[prepared.mask].mean()
                ),
                fold_normal_turn_ge10deg=sampling_region_metrics(
                    heatmap, prepared.mask, fold_region, queries
                ),
                boundary_band=sampling_region_metrics(
                    heatmap, prepared.mask, boundary_band, queries
                ),
            )
        except ValueError as error:
            record.update(status="rejected", reason=str(error))

        records.append(record)

        if (index + 1) % 25 == 0:
            print(json.dumps({"audited_native_captures": index + 1}), flush=True)

    hashed_paths = [Path(manifest), Path(boundary), Path(roi), Path(__file__)]
    source_root = Path(__file__).resolve().parents[1] / "src/oneshotscan"
    hashed_paths.extend(sorted(source_root.rglob("*.py")))
    report = {
        "schema": "oneshotscan-native-fold-sampling-audit-v1",
        "captures": len(records),
        "accepted": sum(row["status"] == "ok" for row in records),
        "rejected": sum(row["status"] != "ok" for row in records),
        "protocol": {
            "input_contract": "ordinary RGB and its predicted boundary",
            "annotation_role": "post-inference fold-region scoring only",
            "composition_frame": "native-capture, isotropic augmentation",
            "uniform_sampling_fraction": 0.25,
            "learned_sampling_fraction": 0.75,
            "interior_queries": query_count,
            "sampling_seed": 131,
            "contour_anchors_included": False,
            "geometric_accuracy_measured": False,
            "validation_status": "repeatedly consumed development split",
            "sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in hashed_paths
            },
        },
        "enrichment": enrichment_summary(records),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in ("manifest", "boundary", "roi", "native-rgb-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)

    parser.add_argument("--query-count", type=int, default=4096)
    arguments = vars(parser.parse_args())
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = audit(**arguments)
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("captures", "accepted", "rejected", "enrichment")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
