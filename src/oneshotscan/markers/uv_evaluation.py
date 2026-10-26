"""Real UVDoc interior-patch mapping and original-RGB restoration evaluation."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.io import (
    load_sample,
    read_manifest,
    read_rgb,
    write_json,
    write_rgb,
)
from oneshotscan.markers.evaluation import _inverse_points
from oneshotscan.geometry.interpolation import (
    BackwardMap,
    dense_backward_map,
    fit_grid_values,
    four_corner_map,
)
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.markers.marker_graph import MarkerGraphResult
from oneshotscan.evaluation.metrics import line_straightness, ms_ssim
from oneshotscan.geometry.resample import resample
from oneshotscan.markers.uv_pipeline import restore_uv_material

METHODS = (
    "cnn-bilinear-unverified-diagnostic",
    "cnn-tps-unverified-diagnostic",
    "graph-coarse-bilinear",
    "graph-dense-bilinear",
    "oracle-corner-homography",
)


def _fit_map(spec, xy, confidence, output_hw, *, method="bilinear"):
    fitted = fit_grid_values(spec, xy, confidence, smoothing=0.02, min_confidence=0.05)
    return dense_backward_map(
        spec,
        fitted.values,
        output_hw,
        method=method,
        confidence=fitted.effective_confidence,
    )


def _material_line_metrics(backward: BackwardMap, truth: np.ndarray) -> dict:
    rows, columns = truth.shape[:2]
    y, x = np.meshgrid(
        np.linspace(0, backward.valid.shape[0] - 1, rows),
        np.linspace(0, backward.valid.shape[1] - 1, columns),
        indexing="ij",
    )
    initial = np.stack((x, y), axis=-1).reshape(-1, 2)
    output, valid = _inverse_points(backward, truth.reshape(-1, 2), initial)
    output = output.reshape(rows, columns, 2)
    valid = valid.reshape(rows, columns)
    result = {"point_coverage": float(valid.mean())}

    for direction in ("horizontal", "vertical"):
        points = output if direction == "horizontal" else output.transpose(1, 0, 2)
        present = valid if direction == "horizontal" else valid.T
        lines = [
            line[mask]
            for line, mask in zip(points, present, strict=True)
            if mask.sum() >= max(2, 0.8 * len(mask))
        ]
        result[direction + "_std_output_px"] = line_straightness(lines, direction)
        result[direction + "_usable_lines"] = len(lines)

    return result


def _cached_graph(arrays, source_hw):
    def native(xy):
        return resize_points(xy, (512, 512), source_hw)

    diagnostics = {
        "input_framing": {
            "input_frame": (
                str(arrays["input_frame"].item())
                if "input_frame" in arrays
                else "native"
            )
        },
        "direction_mode": (
            str(arrays["direction_mode"].item())
            if "direction_mode" in arrays
            else "neural"
        ),
        "centroid_mode": (
            str(arrays["centroid_mode"].item())
            if "centroid_mode" in arrays
            else "peaks"
        ),
        "reference_source": (
            str(arrays["reference_source"].item())
            if "reference_source" in arrays
            else "orientation plus observed contour/count proof"
        ),
        "reference_constraint_repair": {
            "enabled": (
                bool(arrays["reference_constraints_enabled"].item())
                if "reference_constraints_enabled" in arrays
                else None
            ),
            "repaired_components": (
                int(arrays["reference_repaired_components"].item())
                if "reference_repaired_components" in arrays
                else None
            ),
        },
    }

    return MarkerGraphResult(
        native(arrays["xy"]),
        arrays["confidence"].copy(),
        native(arrays["dense_xy"]),
        arrays["dense_confidence"].copy(),
        arrays["dense_reference_verified"].copy(),
        diagnostics,
    )


def _predicted_maps(source, sample, arrays, output_hw):
    rows = np.asarray(sample.metadata["selected_rows"])
    columns = np.asarray(sample.metadata["selected_cols"])
    graph = _cached_graph(arrays, source.shape[:2])
    raw_xy = resize_points(arrays["raw_xy"], sample.image.shape[:2], source.shape[:2])
    graph_reference = graph.dense_reference_verified[np.ix_(rows, columns)].ravel()
    graph_confidence = np.where(graph_reference, graph.confidence, 0.0)
    maps = {}
    failures = {}

    for name, method in (
        ("cnn-bilinear-unverified-diagnostic", "bilinear"),
        ("cnn-tps-unverified-diagnostic", "tps"),
        ("graph-coarse-bilinear", "bilinear"),
    ):
        try:
            xy = graph.xy if name.startswith("graph") else raw_xy
            confidence = (
                graph_confidence
                if name.startswith("graph")
                else arrays["raw_confidence"]
            )
            maps[name] = _fit_map(sample.spec, xy, confidence, output_hw, method=method)
        except ValueError as error:
            failures[name] = str(error)

    try:
        restored = restore_uv_material(
            source,
            graph,
            rows,
            columns,
            output_hw,
            marker_hw=source.shape[:2],
            extent="interior",
        )
        maps["graph-dense-bilinear"] = restored.backward
    except ValueError as error:
        failures["graph-dense-bilinear"] = str(error)

    return maps, failures


def evaluate_uv_restoration(
    manifest_path: str | Path,
    raw_directory: str | Path,
    predictions_directory: str | Path,
    output_directory: str | Path,
    *,
    split: str = "validation",
    allow_test: bool = False,
    output_hw: tuple[int, int] = (321, 217),
) -> dict:
    if split not in {"validation", "test"} or (split == "test" and not allow_test):
        raise ValueError("Restoration development evaluation defaults to validation")

    if min(output_hw) < 176:
        raise ValueError("Image diagnostics require both output dimensions >= 176")

    manifest = Path(manifest_path)
    entries = [entry for entry in read_manifest(manifest) if entry["split"] == split]
    predictions = Path(predictions_directory)
    evidence = json.loads((predictions / "metrics.json").read_text())
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    allowed_sources = {"uvdoc-raw"}

    if split == "test":
        allowed_sources.add("uvdoc-benchmark")

    if (
        not entries
        or any(entry["source_dataset"] not in allowed_sources for entry in entries)
        or evidence["summary"]["manifest_sha256"] != manifest_hash
        or evidence["summary"]["split"] != split
        or {entry["id"] for entry in entries}
        != {entry["id"] for entry in evidence["per_sample"]}
        or evidence["summary"]["pixels_at_resolution"] != 512
    ):
        raise ValueError("Prediction evidence must match the real UVDoc split exactly")

    output = Path(output_directory)

    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Restoration output must be new or verified empty")

    output.mkdir(parents=True, exist_ok=True)
    records = []
    pooled_errors = defaultdict(list)
    pooled_native_errors = defaultdict(list)
    reference_counts = defaultdict(int)

    for number, entry in enumerate(entries):
        identifier = entry["id"]
        sample = load_sample(manifest.parent / entry["path"])
        source_path = Path(raw_directory) / "samples/rgb" / (identifier + ".png")
        source = read_rgb(source_path)

        if source.shape[:2] != tuple(sample.metadata["source_image_hw"]):
            raise ValueError("Native RGB dimensions disagree with capture metadata")

        started = time.perf_counter()

        # Estimated maps are constructed before any dense ground truth is read.
        with np.load(predictions / (identifier + ".npz"), allow_pickle=False) as arrays:
            maps, failures = _predicted_maps(source, sample, arrays, output_hw)

        inference_ms = 1000 * (time.perf_counter() - started)
        rows = sample.metadata["selected_rows"]
        columns = sample.metadata["selected_cols"]
        region = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]

        with np.load(
            manifest.parent / "dense_annotations" / (identifier + ".npz"),
            allow_pickle=False,
        ) as annotation:
            truth = resize_points(
                annotation["xy"][region], (512, 512), source.shape[:2]
            )

        spec = GridSpec(*truth.shape[:2])
        reference = dense_backward_map(spec, truth.reshape(-1, 2), output_hw)
        reference_image = resample(source, reference)
        corners = truth[[0, 0, -1, -1], [0, -1, -1, 0]]

        try:
            maps["oracle-corner-homography"] = four_corner_map(corners, output_hw)
        except ValueError as error:
            failures["oracle-corner-homography"] = str(error)

        for method in METHODS:
            record = {
                "id": identifier,
                "method": method,
                "categories": sample.metadata["capture_metadata"]["sample_info"],
                "estimated_map_construction_ms_all_methods": inference_ms,
            }
            reference_counts[method] += int(reference.valid.sum())

            if method in failures:
                record.update(status="rejected", reason=failures[method])
                records.append(record)
                continue

            backward = maps[method]
            restored = resample(source, backward)
            comparable = restored.valid & reference_image.valid
            normalized = resize_points(backward.xy, source.shape[:2], (512, 512))
            expected = resize_points(reference.xy, source.shape[:2], (512, 512))
            error = np.linalg.norm(normalized - expected, axis=-1)[comparable]
            native_error = np.linalg.norm(backward.xy - reference.xy, axis=-1)[
                comparable
            ]
            pooled_errors[method].append(error)
            pooled_native_errors[method].append(native_error)
            record.update(
                status="ok",
                map_median_error_512px=float(np.median(error)) if len(error) else None,
                map_p95_error_512px=(
                    float(np.quantile(error, 0.95)) if len(error) else None
                ),
                map_median_error_native_source_px=(
                    float(np.median(native_error)) if len(native_error) else None
                ),
                map_p95_error_native_source_px=(
                    float(np.quantile(native_error, 0.95))
                    if len(native_error)
                    else None
                ),
                map_valid_fraction=float(comparable.mean()),
                map_correct_within_1px=int((error <= 1).sum()),
                map_reference_pixels=int(reference.valid.sum()),
                invalid_cells=backward.diagnostics.get("invalid_cells"),
                lines=_material_line_metrics(backward, truth),
                blank_paper_ms_ssim=ms_ssim(restored.image, reference_image.image),
            )
            records.append(record)

            if number < 3:
                directory = output / "examples" / identifier
                write_rgb(directory / (method + ".png"), restored.image)
                write_rgb(
                    directory / (method + "-valid.png"), restored.valid.astype(float)
                )
                np.savez_compressed(
                    directory / (method + "-map.npz"),
                    xy=backward.xy,
                    valid=restored.valid,
                    support=backward.support,
                )
                write_json(
                    directory / "source.json",
                    {
                        "rgb_path": str(source_path),
                        "rgb_sha256": hashlib.sha256(
                            source_path.read_bytes()
                        ).hexdigest(),
                        "sampling": "bilinear from native original RGB pixels",
                    },
                )
                write_rgb(directory / "annotation-reference.png", reference_image.image)

        if (number + 1) % 20 == 0:
            print(f"Restored {number + 1}/{len(entries)} captures", flush=True)

    summary = {}

    for method in METHODS:
        selected = [record for record in records if record["method"] == method]
        successful = [record for record in selected if record["status"] == "ok"]
        errors = (
            np.concatenate(pooled_errors[method])
            if pooled_errors[method]
            else np.empty(0)
        )
        native_errors = (
            np.concatenate(pooled_native_errors[method])
            if pooled_native_errors[method]
            else np.empty(0)
        )
        summary[method] = {
            "captures": len(selected),
            "successful": len(successful),
            "rejected": len(selected) - len(successful),
            "pooled_map_median_error_512px": (
                float(np.median(errors)) if len(errors) else None
            ),
            "pooled_map_p95_error_512px": (
                float(np.quantile(errors, 0.95)) if len(errors) else None
            ),
            "all_reference_recall_1px": int((errors <= 1).sum())
            / reference_counts[method],
            "pooled_map_median_error_native_source_px": (
                float(np.median(native_errors)) if len(native_errors) else None
            ),
            "pooled_map_p95_error_native_source_px": (
                float(np.quantile(native_errors, 0.95)) if len(native_errors) else None
            ),
            "all_reference_recall_1px_native_source": int((native_errors <= 1).sum())
            / reference_counts[method],
            "mean_map_valid_fraction": (
                float(np.mean([record["map_valid_fraction"] for record in successful]))
                if successful
                else None
            ),
            "categories": {},
        }

        for category in ("Perspective", "Curved", "Folded", "Crumpled"):
            group = [
                record for record in selected if record["categories"].get(category)
            ]
            passed = [record for record in group if record["status"] == "ok"]
            tails = [
                record["map_p95_error_512px"]
                for record in passed
                if record["map_p95_error_512px"] is not None
            ]
            summary[method]["categories"][category] = {
                "captures": len(group),
                "rejected": len(group) - len(passed),
                "mean_capture_p95_map_error_512px": (
                    float(np.mean(tails)) if tails else None
                ),
            }

    report = {
        "summary": summary,
        "per_sample": records,
        "split": split,
        "manifest_sha256": manifest_hash,
        "prediction_metrics_sha256": hashlib.sha256(
            (predictions / "metrics.json").read_bytes()
        ).hexdigest(),
        "output_hw": list(output_hw),
        "prediction_reference_constraints": evidence["summary"].get(
            "constrain_references", False
        ),
        "coordinate_error_frame": (
            "512x512 detector and native source image pixels reported separately; "
            "maps sample native original RGB"
        ),
        "reference": (
            "bilinear interpolation of annotated interior UVDoc grid; "
            "not a flatbed scan"
        ),
        "comparison_domain": "interior rows4..84/columns3..57 for the 9x7 profile",
        "cnn_tracks": (
            "unverified geometric diagnostics; not production-accepted references"
        ),
        "oracle_baseline": "four true interior corners; privileged reference baseline",
        "line_protocol": (
            "inverse annotated coordinate lines; "
            "not official UVDoc raster-line metrics"
        ),
        "photometric_limit": (
            "source-image comparison at the annotation-derived map; not official benchmark scores"
            if any(entry["source_dataset"] == "uvdoc-benchmark" for entry in entries)
            else "blank paper; MS-SSIM is diagnostic and does not establish text/OCR quality"
        ),
        "pixels": "bilinear resampling of original RGB; no generated or inpainted texture",
    }
    write_json(output / "restoration-report.json", report)
    return summary
