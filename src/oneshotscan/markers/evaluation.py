"""Synthetic geometry benchmarks with explicit privileged-reference tracks."""

from pathlib import Path

import cv2
import numpy as np

from oneshotscan.geometry.camera import Camera
from oneshotscan.data.io import (
    Sample,
    load_sample,
    read_manifest,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.interpolation import BackwardMap, Creases, four_corner_map
from oneshotscan.geometry.grid import GridSpec, Observation, verify_anchors
from oneshotscan.evaluation.metrics import line_straightness, ms_ssim
from oneshotscan.pipeline.restoration import node_overlay, restore_material
from oneshotscan.geometry.render import rasterize
from oneshotscan.geometry.resample import bilinear_samples, resample
from oneshotscan.markers.synthetic import strip_mesh, surface_nodes

VARIANTS = (
    "homography",
    "grid-bilinear",
    "grid-tps",
    "grid-crease-oracle",
    "dense-oracle-reference",
)


def _synthetic_surface(sample: Sample):
    metadata = sample.metadata

    if metadata.get("source_dataset") != "synthetic-strip":
        raise ValueError(
            "Dense oracle geometry is available only for synthetic-strip samples"
        )

    mesh_spec = GridSpec(metadata["mesh_rows"], metadata["mesh_cols"])
    mesh, _ = strip_mesh(
        metadata["shape_seed"],
        mesh_spec,
        width_m=metadata["width_m"],
        height_m=metadata["height_m"],
    )
    camera = Camera.from_dict(metadata["camera"])
    return mesh, mesh_spec, camera


def synthetic_reference_map(sample: Sample, output_hw: tuple[int, int]) -> BackwardMap:
    mesh, mesh_spec, camera = _synthetic_surface(sample)
    row, column = np.meshgrid(
        np.linspace(0.0, 1.0, output_hw[0]),
        np.linspace(0.0, 1.0, output_hw[1]),
        indexing="ij",
    )
    material_uv = np.stack((column, row), axis=-1).reshape(-1, 2)
    xyz = surface_nodes(mesh, mesh_spec, material_uv)
    projected, depth = camera.project(xyz)
    xy = projected.reshape(*output_hw, 2).astype(np.float32)
    raster = rasterize(mesh, camera)
    observed_depth = cv2.remap(
        raster.depth,
        np.nan_to_num(xy[..., 0], nan=-1),
        np.nan_to_num(xy[..., 1], nan=-1),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    valid = (
        np.isfinite(xy).all(axis=-1)
        & (depth.reshape(output_hw) > 0.0)
        & (xy[..., 0] >= 0.0)
        & (xy[..., 0] <= sample.image.shape[1] - 1)
        & (xy[..., 1] >= 0.0)
        & (xy[..., 1] <= sample.image.shape[0] - 1)
        & (np.abs(observed_depth - depth.reshape(output_hw)) < 0.003)
    )
    return BackwardMap(
        xy,
        valid,
        valid.astype(np.float32),
        {
            "method": "dense-synthetic-ground-truth",
            "visibility_test": "nearest_zbuffer_with_3mm_tolerance",
        },
    )


def _inverse_points(
    backward: BackwardMap, source_xy: np.ndarray, initial_xy: np.ndarray
):
    guess = initial_xy.copy()
    height, width = backward.valid.shape
    derivative_y, derivative_x = np.gradient(backward.xy, axis=(0, 1))

    for _ in range(12):
        projected, inside = bilinear_samples(backward.xy, guess)
        column_derivative, _ = bilinear_samples(derivative_x, guess)
        row_derivative, _ = bilinear_samples(derivative_y, guess)
        residual = projected - source_xy
        determinant = (
            column_derivative[:, 0] * row_derivative[:, 1]
            - column_derivative[:, 1] * row_derivative[:, 0]
        )
        safe = (
            inside & np.isfinite(residual).all(axis=-1) & (np.abs(determinant) > 1e-8)
        )
        step = np.zeros_like(guess)
        step[safe, 0] = (
            row_derivative[safe, 1] * residual[safe, 0]
            - row_derivative[safe, 0] * residual[safe, 1]
        ) / determinant[safe]
        step[safe, 1] = (
            -column_derivative[safe, 1] * residual[safe, 0]
            + column_derivative[safe, 0] * residual[safe, 1]
        ) / determinant[safe]
        guess -= np.clip(step, -16.0, 16.0)
        guess[:, 0] = np.clip(guess[:, 0], 0.0, width - 1)
        guess[:, 1] = np.clip(guess[:, 1], 0.0, height - 1)

    projected, inside = bilinear_samples(backward.xy, guess)
    mask_value, _ = bilinear_samples(backward.valid.astype(float), guess)
    converged = (
        inside
        & (mask_value > 0.99)
        & (np.linalg.norm(projected - source_xy, axis=-1) < 0.05)
    )
    return guess, converged


def synthetic_line_metrics(sample: Sample, backward: BackwardMap) -> dict:
    mesh, mesh_spec, camera = _synthetic_surface(sample)
    line_count = 8
    points_per_line = 64
    along = np.linspace(0.05, 0.95, points_per_line)
    across = np.linspace(0.1, 0.9, line_count)
    result = {}

    for direction in ("horizontal", "vertical"):
        first, second = np.meshgrid(along, across)
        uv = np.stack((first, second), axis=-1)

        if direction == "vertical":
            uv = uv[..., ::-1]

        flattened_uv = uv.reshape(-1, 2)
        source_xy, _ = camera.project(surface_nodes(mesh, mesh_spec, flattened_uv))
        scale = np.array(backward.valid.shape[::-1]) - 1
        initial = flattened_uv * scale
        output_xy, converged = _inverse_points(backward, source_xy, initial)
        output_xy = output_xy.reshape(line_count, points_per_line, 2)
        converged = converged.reshape(line_count, points_per_line)
        lines = [
            points[present]
            for points, present in zip(output_xy, converged, strict=True)
            if present.sum() >= 2
        ]
        result[f"{direction}_line_std_px"] = line_straightness(lines, direction)
        result[f"{direction}_line_point_coverage"] = float(converged.mean())

    result["protocol"] = (
        "synthetic_coordinate_lines; not the official UVDoc raster-line implementation"
    )
    return result


def _image_comparison(source, reference, backward: BackwardMap, filter_name: str):
    restored = resample(source, backward, filter_name=filter_name)
    height, width = backward.valid.shape
    reference = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    selected = restored.valid
    error = restored.image - reference
    mae = float(np.mean(np.abs(error[selected]))) if selected.any() else None
    rmse = float(np.sqrt(np.mean(error[selected] ** 2))) if selected.any() else None
    similarity = (
        ms_ssim(restored.image, reference) if min(height, width) >= 176 else None
    )
    return {
        "mae_on_valid": mae,
        "rmse_on_valid": rmse,
        "ms_ssim_full_output": similarity,
        "valid_fraction": float(selected.mean()),
        "invalid_fill": "white; included in full-output MS-SSIM",
    }, restored


def _map_metrics(backward: BackwardMap, reference: BackwardMap) -> dict:
    comparable = backward.valid & reference.valid
    errors = np.linalg.norm(backward.xy - reference.xy, axis=-1)[comparable]
    return {
        "map_median_error_source_px": float(np.median(errors)) if len(errors) else None,
        "map_p95_error_source_px": (
            float(np.quantile(errors, 0.95)) if len(errors) else None
        ),
        "map_comparison_fraction": float(comparable.mean()),
    }


def _prediction_observation(sample: Sample, model):
    if model is None:
        return Observation(
            sample.spec,
            sample.xy,
            sample.visible.astype(float),
            index_verified=True,
        )

    from oneshotscan.markers.model import predict

    prediction = predict(model, sample.image)
    confidence = prediction["confidence"].copy()
    confidence[confidence < 0.5] = 0.0
    observation = Observation(sample.spec, prediction["xy"], confidence)
    corners = np.array(
        [
            0,
            sample.spec.cols - 1,
            sample.spec.count - 1,
            sample.spec.count - sample.spec.cols,
        ]
    )
    anchors = corners[sample.visible[corners]]
    return verify_anchors(observation, anchors, sample.xy[anchors], tolerance_px=5.0)


def geometry_benchmark(
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    split: str = "test",
    output_width: int = 256,
    checkpoint_path: str | Path | None = None,
    filter_name: str = "bilinear",
) -> dict:
    if output_width < 2 or split not in {"test", "validation"}:
        raise ValueError("Invalid benchmark resolution or split")

    entries = [
        entry for entry in read_manifest(manifest_path) if entry["split"] == split
    ]

    if not entries:
        raise ValueError("No samples in the requested geometric benchmark split")

    root = Path(manifest_path).parent
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    model = None

    if checkpoint_path is not None:
        from oneshotscan.markers.model import load_checkpoint

        from oneshotscan.markers.train import validate_checkpoint_split

        model, metadata = load_checkpoint(checkpoint_path)
        validate_checkpoint_split(metadata, entries, split)

        if metadata.get("mode") != "material":
            raise ValueError(
                "This benchmark compares material-grid restoration methods"
            )

    records = []

    for sample_number, entry in enumerate(entries):
        sample = load_sample(root / entry["path"])

        if sample.metadata["geometry_id"] != entry["geometry_id"]:
            raise ValueError("Benchmark provenance disagrees with the manifest")

        if sample.metadata["mode"] != "material" or sample.texture is None:
            raise ValueError(
                "Geometric comparison requires textured material-grid samples"
            )

        if model is not None and model.config.spec != sample.spec:
            raise ValueError("Detector and benchmark grid shapes differ")

        output_height = round(
            output_width * sample.metadata["height_m"] / sample.metadata["width_m"]
        )
        output_hw = (output_height, output_width)
        reference = synthetic_reference_map(sample, output_hw)
        observation = None
        observation_error = None

        try:
            observation = _prediction_observation(sample, model)
        except ValueError as error:
            observation_error = str(error)

        for variant in VARIANTS:
            record = {"id": entry["id"], "method": variant}

            try:
                if variant == "dense-oracle-reference":
                    backward = reference
                else:
                    if observation_error is not None:
                        raise ValueError(observation_error)

                    if variant == "homography":
                        corners = np.array(
                            [
                                0,
                                sample.spec.cols - 1,
                                sample.spec.count - 1,
                                sample.spec.count - sample.spec.cols,
                            ]
                        )

                        if np.any(observation.confidence[corners] < 0.5):
                            raise ValueError(
                                "A four-corner baseline needs four observed reference corners"
                            )

                        backward = four_corner_map(observation.xy[corners], output_hw)
                    else:
                        method = "tps" if variant == "grid-tps" else "bilinear"
                        creases = None

                        if variant == "grid-crease-oracle":
                            creases = Creases(
                                sample.crease_horizontal, sample.crease_vertical
                            )

                        restoration = restore_material(
                            sample.source_rgb,
                            observation,
                            output_hw,
                            method=method,
                            smoothing=0.15,
                            creases=creases,
                            filter_name=filter_name,
                        )
                        backward = restoration.backward
                        record["geometry_diagnostics"] = restoration.diagnostics

                shaded, restored = _image_comparison(
                    sample.source_rgb, sample.texture, backward, filter_name
                )
                record.update(_map_metrics(backward, reference))
                record["shaded_image"] = shaded
                record["lines"] = synthetic_line_metrics(sample, backward)

                if sample.unshaded_rgb is not None:
                    unshaded, _ = _image_comparison(
                        sample.unshaded_rgb, sample.texture, backward, filter_name
                    )
                    record["lighting_free_image"] = unshaded

                record["status"] = "ok"

                if sample_number < 2:
                    directory = output_directory / "examples" / entry["id"]
                    write_rgb(directory / f"{variant}.png", restored.image)
                    write_rgb(
                        directory / f"{variant}-valid.png",
                        restored.valid.astype(np.float32),
                    )
                    write_rgb(directory / "input-markers.png", sample.image)
                    write_rgb(directory / "source.png", sample.source_rgb)

                    if observation is not None:
                        write_rgb(
                            directory / "nodes.png",
                            node_overlay(
                                sample.image, observation.xy, observation.confidence
                            ),
                        )
            except ValueError as error:
                record["status"] = "rejected"
                record["reason"] = str(error)

            records.append(record)

    summary = {}

    for variant in VARIANTS:
        selected = [record for record in records if record["method"] == variant]
        successful = [record for record in selected if record["status"] == "ok"]
        metrics = {
            "samples": len(selected),
            "successful": len(successful),
            "rejected": len(selected) - len(successful),
        }

        for field in (
            "map_median_error_source_px",
            "map_p95_error_source_px",
            "map_comparison_fraction",
        ):
            values = [
                record[field] for record in successful if record[field] is not None
            ]
            metrics[f"mean_sample_{field}"] = float(np.mean(values)) if values else None

        for plane in ("shaded_image", "lighting_free_image"):
            values = [
                record[plane]["ms_ssim_full_output"]
                for record in successful
                if plane in record and record[plane]["ms_ssim_full_output"] is not None
            ]
            metrics[f"mean_{plane}_ms_ssim_full_output"] = (
                float(np.mean(values)) if values else None
            )

        for direction in ("horizontal", "vertical"):
            field = f"{direction}_line_std_px"
            values = [
                record["lines"][field]
                for record in successful
                if record["lines"][field] is not None
            ]
            metrics[f"mean_{field}"] = float(np.mean(values)) if values else None

        summary[variant] = metrics

    report = {
        "dataset_split": split,
        "samples": len(entries),
        "track": (
            "oracle_marker_coordinates"
            if model is None
            else "learned_detector_with_oracle_external_corner_anchors"
        ),
        "crease_prior": "ground_truth_creases_only_in_grid-crease-oracle",
        "dense_reference": "privileged_synthetic_mesh_and_calibration; not detector evidence",
        "isometry_in_2d_methods": False,
        "filter": filter_name,
        "summary": summary,
        "per_sample": records,
    }
    write_json(output_directory / "geometry-report.json", report)
    return report
