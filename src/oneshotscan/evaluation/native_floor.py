"""Annotation-only diagnostics for native-pixel fitting and boundary errors."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

from oneshotscan.aspect.shape import material_dimensions
from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.data.io import write_json
from oneshotscan.data.native_rgb_data import native_validation_composition
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.inverse_map import inverse_points
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    distribution,
    rejected_errors,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.cloud import regularize_cloud
from oneshotscan.geometry.compact_grid import transform_points
from oneshotscan.geometry.forward_inference import boundary_queries
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.interpolation import BackwardMap, BilinearGridMap
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.geometry.rgb_rectification import (
    automatic_output_shape,
    rgb_backward_map,
)
from oneshotscan.roi.model import load_roi_checkpoint, predict_roi
from oneshotscan.roi.sampling import sample_image_queries


SETTINGS = ((65, 49, 0.2), (65, 49, 0.05), (89, 61, 0.2))


def annotation_map(reference_xy):
    reference = np.asarray(reference_xy, dtype=np.float64)

    if (
        reference.ndim != 3
        or reference.shape[-1] != 2
        or min(reference.shape[:2]) < 3
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Oracle diagnostics need a finite complete reference grid")

    valid = np.ones(reference.shape[:2], dtype=bool)
    return BackwardMap(reference, valid, valid.astype(float), {})


def oracle_query_pairs(reference_xy, source_xy):
    """Invert the annotated bilinear field; retain convergence as explicit support."""
    backward = annotation_map(reference_xy)
    source = np.asarray(source_xy, dtype=np.float64)

    if source.ndim != 2 or source.shape[-1] != 2 or not np.isfinite(source).all():
        raise ValueError("Oracle queries need finite source-photo XY coordinates")

    nearest = cKDTree(backward.xy.reshape(-1, 2)).query(source)[1]
    rows, columns = np.unravel_index(nearest, backward.valid.shape)
    initial = np.column_stack((columns, rows)).astype(float)
    material_pixels, observed = inverse_points(backward, source, initial)
    scale = np.asarray(backward.valid.shape[::-1]) - 1
    return material_pixels / scale, observed


def native_field_errors(backward, reference_xy, image_hw):
    """Use the primary fixed material lattice and native rejection penalties."""
    image_hw = np.asarray(image_hw, dtype=float)

    if (
        image_hw.shape != (2,)
        or not np.isfinite(image_hw).all()
        or (image_hw < 2).any()
    ):
        raise ValueError("Native scoring needs finite source height and width")

    material = unit_lattice(METRIC_HW).reshape(-1, 2)
    output_xy = material * (np.asarray(backward.valid.shape[::-1]) - 1)
    mapped, inside = bilinear_samples(backward.xy, output_xy)
    supported, _ = bilinear_samples(backward.valid.astype(float), output_xy)
    expected = sample_grid(reference_xy, material)
    delta = mapped - expected
    missing = ~inside | (supported < 0.999) | ~np.isfinite(delta).all(axis=-1)
    source = np.linalg.norm(delta, axis=-1)
    normalized = np.linalg.norm(delta * (320 / image_hw[::-1]), axis=-1)
    source[missing] = np.hypot(*image_hw)
    normalized[missing] = np.hypot(320, 320)
    return {"dense_source": source, "dense_normalized": normalized}


def grid_map(xy):
    spec = GridSpec(*xy.shape[:2])
    interpolator = BilinearGridMap.prepare(spec, xy.reshape(-1, 2))
    material = unit_lattice(METRIC_HW)
    return interpolator.sample(material[..., 1], material[..., 0])


def summarize_methods(records, pooled):
    result = {}

    for name, values in pooled.items():
        result[name] = {
            "captures": len(records),
            "rejected": sum(
                record["methods"][name]["status"] != "ok" for record in records
            ),
            "source_px": distribution(values["dense_source"]),
            "320eq_px": distribution(values["dense_normalized"]),
        }

    return result


def audit_native_floor(manifest, native_rgb_root, boundary, roi, output):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Native oracle diagnostics require a fresh output")

    pages = RGBPages(manifest, "validation")

    if len(pages) != 126:
        raise ValueError("This native development protocol requires all 126 captures")

    boundary_model, _ = load_boundary_checkpoint(boundary)
    roi_model, roi_metadata = load_roi_checkpoint(roi)
    manifest_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()

    if roi_metadata.get("manifest_sha256") != manifest_hash:
        raise ValueError("Oracle diagnostic ROI must match the evaluated corpus")

    output.mkdir(parents=True)
    records, pooled = [], {}
    scoring_material = unit_lattice(METRIC_HW)

    for index, entry in enumerate(pages.entries):
        image, _, xy, _ = native_validation_composition(
            pages, index, native_rgb_root, isotropic_augmentation=True
        )
        corners = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
        origin = int(np.argmin(corners.sum(axis=-1)))
        reference = np.rot90(xy, origin).copy()
        record = {"id": entry["id"], "input_hw": list(image.shape[:2]), "methods": {}}

        def measure(name, operation):
            try:
                backward = operation()
            except ValueError as error:
                values = rejected_errors(image)
                details = {"status": "rejected", "reason": str(error)}
            else:
                values = native_field_errors(backward, reference, image.shape[:2])
                details = {"status": "ok"}

            details.update(
                source_px=distribution(values["dense_source"]),
                normalized_320eq_px=distribution(values["dense_normalized"]),
            )
            record["methods"][name] = details
            aggregate = pooled.setdefault(
                name, {"dense_source": [], "dense_normalized": []}
            )

            for key in aggregate:
                aggregate[key].extend(values[key].tolist())

        # This identity check exposes accidental scoring-frame changes.
        measure("annotation_identity", lambda: annotation_map(reference))

        try:
            predicted_boundary = predict_boundary(boundary_model, image)
            importance = predict_roi(roi_model, image, predicted_boundary)
        except ValueError as error:
            reason = str(error)

            def unavailable_input():
                raise ValueError(reason)

            names = ["annotation_grid_predicted_boundary"]

            for rows, columns, smoothing in SETTINGS:
                name = f"cloud_{rows}x{columns}_s{smoothing}"
                names.extend((name, name + "_predicted_boundary"))

            for name in names:
                measure(name, unavailable_input)

            record["oracle_queries"] = {
                "requested": 4352,
                "supported": 0,
                "unsupported": 4352,
                "input_preparation_rejected": True,
            }
            records.append(record)
            write_json(output / "records.json", records)
            continue

        prepared = importance["foreground"]
        generator = torch.Generator().manual_seed(131)
        samples = sample_image_queries(
            torch.from_numpy(importance["foreground_heatmap"]),
            prepared.mask,
            4096,
            uniform_fraction=0.25,
            generator=generator,
        )[0].numpy()
        anchors = boundary_queries(prepared.mask, 256)
        image_queries = np.concatenate((samples, anchors))
        source_queries = transform_points(image_queries, prepared.unit_to_photo)
        material_uv, observed = oracle_query_pairs(reference, source_queries)
        record["oracle_queries"] = {
            "requested": len(image_queries),
            "supported": int(observed.sum()),
            "unsupported": int((~observed).sum()),
            "inversion_convergence_tolerance_source_px": 0.05,
        }
        material_width, material_height = material_dimensions(
            np.rot90(pages.samples[index]["xyz"], origin)
        )
        output_hw = automatic_output_shape(material_width / material_height, reference)
        measure(
            "annotation_grid_predicted_boundary",
            lambda: rgb_backward_map(predicted_boundary, reference, output_hw),
        )

        for rows, columns, smoothing in SETTINGS:
            name = f"cloud_{rows}x{columns}_s{smoothing}"

            try:
                if observed.sum() < 16:
                    raise ValueError("Too few supported annotation oracle queries")

                fitted = regularize_cloud(
                    image_queries[observed],
                    material_uv[observed],
                    np.zeros((int(observed.sum()), 3)),
                    grid_hw=(rows, columns),
                    smoothing=smoothing,
                )
                fitted_xy = transform_points(fitted["xy_unit"], prepared.unit_to_photo)
            except ValueError as error:
                reason = str(error)

                def failed_fit():
                    raise ValueError(reason)

                measure(name, failed_fit)
                measure(name + "_predicted_boundary", failed_fit)
                continue

            measure(name, lambda: grid_map(fitted_xy))
            measure(
                name + "_predicted_boundary",
                lambda: rgb_backward_map(predicted_boundary, fitted_xy, output_hw),
            )

        records.append(record)
        write_json(output / "records.json", records)

        if len(records) % 25 == 0:
            print(json.dumps({"audited_native_captures": len(records)}), flush=True)

    report = {
        "schema": "oneshotscan-native-oracle-floor-v1",
        "role": "annotation oracle diagnostic; unavailable to RGB-only inference",
        "qualifies_model_accuracy": False,
        "complete_validation_split": True,
        "metric_grid_hw": list(scoring_material.shape[:2]),
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y scaled separately to 320",
        "composition_frame": "native-capture with isotropic augmentation",
        "oracle_support_policy": "unsupported fitting queries excluded and counted",
        "scoring_support_policy": "all scoring points and capture failures retained",
        "output_shape_policy": "annotation aspect at automatic oracle-grid source sampling",
        "manifest_sha256": manifest_hash,
        "boundary_sha256": hashlib.sha256(Path(boundary).read_bytes()).hexdigest(),
        "roi_sha256": hashlib.sha256(Path(roi).read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dependency_source_sha256": {
            str(path.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
        },
        "methods": summarize_methods(records, pooled),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--roi", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = audit_native_floor(**vars(arguments))
    print(json.dumps(report["methods"], indent=2))


if __name__ == "__main__":
    main()
