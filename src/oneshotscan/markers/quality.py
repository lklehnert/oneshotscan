"""Development evaluation for real UV dots, dense indexing, and grid tracing."""

import hashlib
import heapq
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oneshotscan.markers.coded_reference import (
    detect_coded_references,
    outside_reference_regions,
)
from oneshotscan.data.io import (
    load_sample,
    read_manifest,
    read_rgb,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.grid import GridSpec, resize_points
from oneshotscan.markers.framing import framing_receipt, predict_marker_image
from oneshotscan.markers.macro_directions import (
    observed_macro_directions,
    validate_direction_mode,
)
from oneshotscan.markers.marker_graph import (
    detect_uv_centroids,
    match_marker_grid,
    sample_mask,
    uv_paper_mask,
)


def sample_pitch_directions(
    field_px: np.ndarray,
    markers: np.ndarray,
    native_hw: tuple[int, int],
    prediction_hw: tuple[int, int],
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
) -> np.ndarray:
    """Sample a stride-centered right/down field at observed native dot centers."""
    field = np.asarray(field_px, dtype=np.float32)
    markers = np.asarray(markers, dtype=float)
    row_step = float(np.diff(selected_rows).mean())
    column_step = float(np.diff(selected_columns).mean())

    if (
        field.ndim != 3
        or field.shape[0] != 4
        or min(field.shape[1:]) < 2
        or markers.ndim != 2
        or markers.shape[1:] != (2,)
        or not np.isfinite(field).all()
        or not np.isfinite(markers).all()
        or min(*native_hw, *prediction_hw) < 2
        or not np.isfinite([row_step, column_step]).all()
        or min(row_step, column_step) <= 0
    ):
        raise ValueError(
            "Dense pitch sampling needs finite fields and resolved grid steps"
        )

    if not len(markers):
        return np.empty((0, 2, 2))

    field_hw = field.shape[1:]
    field_xy = resize_points(markers, native_hw, field_hw).astype(np.float32)
    vectors = cv2.remap(
        field.transpose(1, 2, 0),
        field_xy[:, 0, None],
        field_xy[:, 1, None],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1, 4)
    native_scale = np.asarray(native_hw[::-1]) / np.asarray(prediction_hw[::-1])
    vectors = vectors.reshape(-1, 2, 2) * native_scale
    vectors[:, 0] /= column_step
    vectors[:, 1] /= row_step
    return vectors[:, ::-1].copy()


def refine_uv_prediction(
    marker_image: np.ndarray,
    prediction: dict,
    spec: GridSpec,
    selected_rows: np.ndarray,
    selected_columns: np.ndarray,
    *,
    prediction_hw: tuple[int, int],
    dense_shape: tuple[int, int] = (89, 61),
    orientation_verified: bool = False,
    reference_mode: str = "contour",
    constrain_references: bool = False,
    optimize_cycles: bool = False,
    centroid_mode: str = "peaks",
    direction_mode: str = "neural",
):
    validate_direction_mode(
        direction_mode,
        reference_mode,
        centroid_mode,
        spec,
        selected_rows,
        selected_columns,
    )

    if direction_mode == "macro-tps" and (
        prediction.get("neighbor_semantics", "global") != "global"
        or tuple(dense_shape) != (89, 61)
    ):
        raise ValueError(
            "Macro TPS directions require global coarse-interval vectors and an 89x61 lattice"
        )

    if reference_mode not in {"contour", "coded"}:
        raise ValueError("Reference mode must be contour or coded")

    if constrain_references and reference_mode != "coded":
        raise ValueError(
            "Reference-constrained repair requires pixel-decoded coded references"
        )

    if optimize_cycles and reference_mode != "coded":
        raise ValueError("Cycle optimization requires pixel-decoded coded references")

    reference_started = time.perf_counter()
    anchors = (
        detect_coded_references(marker_image) if reference_mode == "coded" else None
    )
    reference_ms = 1000 * (time.perf_counter() - reference_started)
    native_hw = marker_image.shape[:2]
    scale = np.asarray(native_hw[::-1]) / np.asarray(prediction_hw[::-1])
    coarse_xy = resize_points(prediction["xy"], prediction_hw, native_hw)
    neighbors = np.asarray(prediction["neighbors_px"]).reshape(spec.count, 4)
    neighbors = neighbors * np.tile(scale, 2)
    field = neighbors.reshape(spec.rows, spec.cols, 4)
    right = field[:, :-1, :2] / np.diff(selected_columns).mean()
    down = field[:-1, :, 2:] / np.diff(selected_rows).mean()
    pitch = float(
        np.median(
            np.r_[
                np.linalg.norm(right, axis=-1).ravel(),
                np.linalg.norm(down, axis=-1).ravel(),
            ]
        )
    )

    if centroid_mode == "peaks":
        markers, strengths = detect_uv_centroids(marker_image, pitch)
    else:
        markers, strengths = detect_uv_centroids(
            marker_image, pitch, mode=centroid_mode
        )

    paper_mask = uv_paper_mask(marker_image) if orientation_verified else None

    if paper_mask is not None and paper_mask.any():
        distance = cv2.distanceTransform(paper_mask.astype(np.uint8), cv2.DIST_L2, 5)
        integer = np.rint(markers).astype(int)
        integer[:, 0] = np.clip(integer[:, 0], 0, paper_mask.shape[1] - 1)
        integer[:, 1] = np.clip(integer[:, 1], 0, paper_mask.shape[0] - 1)
        selected = sample_mask(paper_mask, markers)
        selected &= distance[integer[:, 1], integer[:, 0]] > 0.15 * pitch
        markers = markers[selected]
        strengths = strengths[selected]

    if anchors is not None:
        selected = outside_reference_regions(markers, anchors)
        markers = markers[selected]
        strengths = strengths[selected]

    marker_directions = None

    if "pitch_field_px" in prediction:
        marker_directions = sample_pitch_directions(
            prediction["pitch_field_px"],
            markers,
            native_hw,
            prediction_hw,
            selected_rows,
            selected_columns,
        )

    macro_receipt = None

    if direction_mode == "macro-tps":
        # `neighbors` still spans full coarse intervals; only native xy scaling
        # occurred above. The macro helper divides by 9/10 exactly once.
        native_coarse_interval_vectors = neighbors
        marker_directions, macro_receipt = observed_macro_directions(
            marker_image,
            markers,
            coarse_xy,
            np.asarray(prediction["confidence"]),
            native_coarse_interval_vectors,
        )

    graph = match_marker_grid(
        markers,
        strengths,
        coarse_xy,
        spec,
        selected_rows,
        selected_columns,
        dense_shape,
        neighbors_px=neighbors,
        neighbors_are_local=prediction.get("neighbor_semantics")
        in {"local-pitch", "dense-pitch"},
        marker_directions_px=marker_directions,
        paper_mask=paper_mask if reference_mode == "contour" else None,
        orientation_verified=orientation_verified,
        coded_anchors=anchors,
        constrain_references=constrain_references,
        optimize_cycles=optimize_cycles,
        refine_spacing=direction_mode != "macro-tps",
    )
    graph.diagnostics["reference_decode_ms"] = reference_ms
    graph.diagnostics["centroid_mode"] = centroid_mode
    graph.diagnostics["direction_mode"] = direction_mode

    if macro_receipt is not None:
        graph.diagnostics["macro_direction_profile"] = macro_receipt

    return graph, markers, strengths


def _distribution(errors: list[float]) -> dict:
    if not errors:
        return {"median_px": None, "p95_px": None}

    return {
        "median_px": float(np.median(errors)),
        "p95_px": float(np.quantile(errors, 0.95)),
    }


def score_verified_assignments(
    predicted: np.ndarray,
    truth: np.ndarray,
    assigned: np.ndarray,
    verified: np.ndarray,
    truth_tree: cKDTree,
    expected_index: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Count unassigned and unverified nodes as misses in reference-backed scores."""
    predicted = np.asarray(predicted)
    truth = np.asarray(truth)
    assigned = np.asarray(assigned, dtype=bool)
    verified = np.asarray(verified, dtype=bool)
    expected_index = np.asarray(expected_index)

    if (
        predicted.shape != truth.shape
        or truth.shape != (*assigned.shape, 2)
        or assigned.shape != verified.shape
        or expected_index.shape != assigned.shape
        or not np.isfinite(truth).all()
    ):
        raise ValueError("Verified assignment arrays must share the nominal grid")

    selected = assigned & verified & np.isfinite(predicted).all(axis=-1)
    errors = np.linalg.norm(predicted[selected] - truth[selected], axis=-1)
    nearest = truth_tree.query(predicted[selected])[1]
    metrics = {
        "total_nodes": assigned.size,
        "assigned_nodes": int(selected.sum()),
        "correct_within_1px": int((errors <= 1).sum()),
        "correct_within_3px": int((errors <= 3).sum()),
        "wrong_dense_index": int((nearest != expected_index[selected]).sum()),
    }
    return metrics, errors


def summarize_verified_assignments(records: list[dict], errors: list[float]) -> dict:
    counts = {
        key: sum(record[key] for record in records)
        for key in (
            "total_nodes",
            "assigned_nodes",
            "correct_within_1px",
            "correct_within_3px",
            "wrong_dense_index",
        )
    }
    total = max(counts["total_nodes"], 1)
    assigned = max(counts["assigned_nodes"], 1)
    return {
        **counts,
        "coverage": counts["assigned_nodes"] / total,
        "recall_1px": counts["correct_within_1px"] / total,
        "recall_3px": counts["correct_within_3px"] / total,
        "index_error_rate_among_assigned": counts["wrong_dense_index"] / assigned,
        "matched_localization": _distribution(errors),
        "missing_or_unverified_nodes_are_misses": True,
    }


def _save_overlays(output: Path, worst: list) -> None:
    for _, identifier, image, expected, actual in worst:
        overlay = np.rint(image * 255).astype(np.uint8)

        for truth, found in zip(expected, actual, strict=True):
            start = tuple(np.rint(truth).astype(int))
            cv2.circle(overlay, start, 3, (20, 255, 20), 1, cv2.LINE_AA)

            if np.isfinite(found).all():
                end = tuple(np.rint(found).astype(int))
                cv2.line(overlay, start, end, (255, 70, 30), 1, cv2.LINE_AA)
                cv2.circle(overlay, end, 2, (255, 40, 40), -1, cv2.LINE_AA)

        write_rgb(output / "overlays" / (identifier + ".png"), overlay)


def resize_prediction_frame(prediction: dict, source_hw, target_hw) -> dict:
    """Resize decoded positions and vector units; retain field spatial resolution."""
    result = dict(prediction)
    result["xy"] = resize_points(prediction["xy"], source_hw, target_hw)
    scale = np.asarray(target_hw[::-1]) / np.asarray(source_hw[::-1])
    result["neighbors_px"] = (
        np.asarray(prediction["neighbors_px"]).reshape(-1, 2, 2) * scale
    )

    if "anchors_px" in prediction:
        result["anchors_px"] = resize_points(
            prediction["anchors_px"], source_hw, target_hw
        )

    if "pitch_field_px" in prediction:
        field = np.asarray(prediction["pitch_field_px"])

        if field.ndim != 3 or field.shape[0] != 4:
            raise ValueError("Pitch fields require four right/down xy channels")

        result["pitch_field_px"] = field * np.tile(scale, 2)[:, None, None]

    return result


def evaluate_uv_graph(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    raw_directory: str | Path,
    output_directory: str | Path,
    *,
    split: str = "validation",
    device: str = "cpu",
    allow_test: bool = False,
    tflite_path: str | Path | None = None,
    reference_mode: str = "contour",
    constrain_references: bool = False,
    inference_input: str = "native",
    input_frame: str = "native",
    centroid_mode: str = "peaks",
    direction_mode: str = "neural",
) -> dict:
    import torch

    from oneshotscan.markers.model import load_checkpoint, predict
    from oneshotscan.markers.train import validate_checkpoint_split

    if split not in {"validation", "test"} or (split == "test" and not allow_test):
        raise ValueError("Graph development evaluation defaults to validation only")

    if centroid_mode not in {"peaks", "components"}:
        raise ValueError("Centroid mode must be peaks or components")

    if direction_mode not in {"neural", "macro-tps"}:
        raise ValueError("Direction mode must be neural or macro-tps")

    if direction_mode == "macro-tps" and (
        reference_mode != "coded" or centroid_mode != "components"
    ):
        raise ValueError(
            "Macro TPS directions require coded references and component centroids"
        )

    frame_receipt = framing_receipt(input_frame)

    if input_frame != "native" and inference_input != "native":
        raise ValueError("Canvas framing requires native marker pixels")

    if inference_input not in {"native", "sample"}:
        raise ValueError("Inference input must be native or sample")

    if device not in {"cpu", "cuda"}:
        raise ValueError("Evaluation device must be cpu or cuda")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but unavailable")

    output = Path(output_directory)

    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Quality output must be new or verified empty")

    manifest = Path(manifest_path)
    entries = [entry for entry in read_manifest(manifest) if entry["split"] == split]

    allowed_sources = {"uvdoc-raw"}

    if split == "test":
        allowed_sources.add("uvdoc-benchmark")

    if not entries or any(
        entry["source_dataset"] not in allowed_sources for entry in entries
    ):
        raise ValueError("UV graph evaluation needs UVDoc marker-channel data")

    model, metadata = load_checkpoint(checkpoint_path)
    validate_checkpoint_split(metadata, entries, split)

    if metadata.get("mode") != "material":
        raise ValueError("UVDoc graph tracing requires material-coordinate indices")

    torch.set_num_threads(2)
    runtime = "pytorch-" + device
    runner = None

    if tflite_path is not None:
        from oneshotscan.markers.export import TFLiteRunner

        runner = TFLiteRunner(tflite_path)
        runtime = "tensorflow-lite-int8-cpu"
    else:
        model.to(device).eval()

    output.mkdir(parents=True, exist_ok=True)
    errors = []
    raw_errors = []
    dense_errors = []
    verified_coarse_errors = []
    verified_dense_errors = []
    centroid_errors = []
    coarse_count = 0
    dense_count = 0
    dense_total = 0
    wrong_indices = 0
    raw_wrong_indices = 0
    wrong_dense_indices = 0
    per_sample = []
    worst = []
    durations = []
    pixel_hw = None

    for entry in entries:
        sample = load_sample(manifest.parent / entry["path"])

        if pixel_hw is None:
            pixel_hw = sample.image.shape[:2]
        elif pixel_hw != sample.image.shape[:2]:
            raise ValueError(
                "Quality metrics require one shared stored-label pixel frame"
            )

        if (
            sample.spec != model.config.spec
            or sample.metadata["geometry_id"] != entry["geometry_id"]
            or sample.metadata["source_dataset"] != entry["source_dataset"]
        ):
            raise ValueError("Capture provenance disagrees with the selected split")

        marker_path = Path(raw_directory) / "samples/uv" / (entry["id"] + ".png")
        marker_image = read_rgb(marker_path)
        native_hw = marker_image.shape[:2]
        inference_image = marker_image if inference_input == "native" else sample.image

        def predictor(pixels):
            return (
                runner.predict(pixels, model.config)
                if runner is not None
                else predict(model, pixels)
            )

        prediction = predict_marker_image(
            predictor,
            inference_image,
            input_frame=input_frame,
            topology_output=model.config.topology_output,
        )

        if inference_input == "native":
            prediction = resize_prediction_frame(
                prediction, native_hw, sample.image.shape[:2]
            )

        rows = np.array(sample.metadata["selected_rows"])
        columns = np.array(sample.metadata["selected_cols"])
        started = time.perf_counter()
        graph, markers, strengths = refine_uv_prediction(
            marker_image,
            prediction,
            model.config.spec,
            rows,
            columns,
            prediction_hw=sample.image.shape[:2],
            # UVDoc's annotation convention supplies the capture orientation.
            orientation_verified=True,
            reference_mode=reference_mode,
            constrain_references=constrain_references,
            centroid_mode=centroid_mode,
            direction_mode=direction_mode,
        )
        graph.diagnostics["input_framing"] = frame_receipt
        duration_ms = 1000 * (time.perf_counter() - started)
        durations.append(duration_ms)
        refined = resize_points(graph.xy, native_hw, pixel_hw)
        matched = np.isfinite(refined).all(axis=-1) & (graph.confidence > 0)
        error = np.full(model.config.spec.count, np.inf)
        error[matched] = np.linalg.norm(refined[matched] - sample.xy[matched], axis=-1)
        errors.extend(error[matched].tolist())
        raw_error = np.linalg.norm(prediction["xy"] - sample.xy, axis=-1)
        raw_errors.extend(raw_error.tolist())
        coarse_count += int(matched.sum())
        annotation_path = manifest.parent / "dense_annotations" / (entry["id"] + ".npz")

        with np.load(annotation_path) as arrays:
            truth_dense = arrays["xy"]

        truth_tree = cKDTree(truth_dense[1:-1, 1:-1].reshape(-1, 2))
        nominal = ((rows[:, None] - 1) * 59 + (columns - 1)).reshape(-1)
        nearest = truth_tree.query(refined[matched])[1]
        sample_wrong = int((nearest != nominal[matched]).sum())
        wrong_indices += sample_wrong
        raw_nearest = truth_tree.query(prediction["xy"])[1]
        raw_wrong_indices += int((raw_nearest != nominal).sum())
        dense_refined = resize_points(graph.dense_xy, native_hw, pixel_hw)
        region = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        dense_matched = np.isfinite(dense_refined[region]).all(axis=-1)
        dense_matched &= graph.dense_confidence[region] > 0
        dense_error = np.full(dense_matched.shape, np.inf)
        dense_error[dense_matched] = np.linalg.norm(
            dense_refined[region][dense_matched] - truth_dense[region][dense_matched],
            axis=-1,
        )
        dense_errors.extend(dense_error[dense_matched].tolist())
        dense_count += int(dense_matched.sum())
        dense_total += dense_matched.size
        nominal_rows, nominal_columns = np.meshgrid(
            np.arange(rows[0], rows[-1] + 1),
            np.arange(columns[0], columns[-1] + 1),
            indexing="ij",
        )
        expected_index = (nominal_rows - 1) * 59 + (nominal_columns - 1)
        dense_nearest = truth_tree.query(dense_refined[region][dense_matched])[1]
        sample_dense_wrong = int((dense_nearest != expected_index[dense_matched]).sum())
        wrong_dense_indices += sample_dense_wrong
        coarse_verified = graph.dense_reference_verified[np.ix_(rows, columns)].reshape(
            -1
        )
        verified_coarse, coarse_errors = score_verified_assignments(
            refined,
            sample.xy,
            matched,
            coarse_verified,
            truth_tree,
            nominal,
        )
        verified_dense, proven_dense_errors = score_verified_assignments(
            dense_refined[region],
            truth_dense[region],
            dense_matched,
            graph.dense_reference_verified[region],
            truth_tree,
            expected_index,
        )
        verified_coarse_errors.extend(coarse_errors.tolist())
        verified_dense_errors.extend(proven_dense_errors.tolist())
        detected_xy = resize_points(markers, native_hw, pixel_hw)

        if len(detected_xy):
            centroid_error = cKDTree(detected_xy).query(
                truth_dense[region].reshape(-1, 2)
            )[0]
        else:
            centroid_error = np.full(dense_matched.size, np.inf)

        centroid_errors.extend(centroid_error.tolist())
        record = {
            "id": entry["id"],
            "native_marker_sha256": hashlib.sha256(
                marker_path.read_bytes()
            ).hexdigest(),
            "reference_verified_coarse": verified_coarse,
            "reference_verified_dense": verified_dense,
            "coarse_matched": int(matched.sum()),
            "coarse_correct_within_1px": int((error <= 1).sum()),
            "coarse_correct_within_3px": int((error <= 3).sum()),
            "coarse_wrong_dense_index": sample_wrong,
            "dense_matched": int(dense_matched.sum()),
            "dense_correct_within_1px": int((dense_error <= 1).sum()),
            "dense_correct_within_3px": int((dense_error <= 3).sum()),
            "dense_wrong_index": sample_dense_wrong,
            "median_matched_px": (
                float(np.median(error[matched])) if matched.any() else None
            ),
            "graph_refinement_ms": duration_ms,
            "components": graph.diagnostics["components"],
            "reference_constraint_repair": graph.diagnostics[
                "reference_constraint_repair"
            ],
            "markers": len(markers),
            "decoded_reference_ids": graph.diagnostics["coded_reference_ids"],
            "index_reference_verified": graph.diagnostics["index_reference_verified"],
            "boundary_verified_assigned_fraction": graph.diagnostics[
                "boundary_verified_assigned_fraction"
            ],
        }
        per_sample.append(record)
        np.savez_compressed(
            output / (entry["id"] + ".npz"),
            raw_xy=prediction["xy"],
            raw_confidence=prediction["confidence"],
            raw_neighbors_px=prediction["neighbors_px"],
            xy=refined,
            confidence=graph.confidence,
            dense_xy=dense_refined,
            dense_confidence=graph.dense_confidence,
            dense_reference_verified=graph.dense_reference_verified,
            coarse_reference_verified=coarse_verified,
            detected_xy=detected_xy,
            detected_strength=strengths,
            reference_source=np.array(graph.diagnostics["reference_source"]),
            reference_mode=np.array(reference_mode),
            centroid_mode=np.array(centroid_mode),
            direction_mode=np.array(direction_mode),
            input_frame=np.array(input_frame),
            reference_constraints_enabled=np.array(constrain_references),
            reference_repaired_components=np.array(
                graph.diagnostics["reference_constraint_repair"]["repaired_components"]
            ),
            decoded_reference_ids=np.asarray(
                graph.diagnostics["coded_reference_ids"], dtype=int
            ),
            **(
                {"pitch_field_px": prediction["pitch_field_px"]}
                if "pitch_field_px" in prediction
                else {}
            ),
        )
        heapq.heappush(
            worst,
            (int((error > 1).sum()), entry["id"], sample.image, sample.xy, refined),
        )

        if len(worst) > 8:
            heapq.heappop(worst)

        if len(per_sample) % 20 == 0:
            print(f"Evaluated {len(per_sample)}/{len(entries)} captures", flush=True)

    _save_overlays(output, worst)
    coarse_total = len(entries) * model.config.spec.count
    summary = {
        "split": split,
        "runtime": runtime,
        "integer_artifact_sha256": (
            hashlib.sha256(Path(tflite_path).read_bytes()).hexdigest()
            if tflite_path is not None
            else None
        ),
        "samples": len(entries),
        "pixels_at_resolution": pixel_hw[0] if pixel_hw[0] == pixel_hw[1] else None,
        "coordinate_frame_hw": list(pixel_hw),
        "model_input_resolution": model.config.image_size,
        "model_checkpoint_sha256": hashlib.sha256(
            Path(checkpoint_path).read_bytes()
        ).hexdigest(),
        "source_datasets": sorted({entry["source_dataset"] for entry in entries}),
        "reference_mode": reference_mode,
        "constrain_references": constrain_references,
        "inference_input": inference_input,
        "input_framing": frame_receipt,
        "centroid_mode": centroid_mode,
        "direction_mode": direction_mode,
        "direction_source_sha256": (
            hashlib.sha256(
                Path(__file__).with_name("macro_directions.py").read_bytes()
            ).hexdigest()
            if direction_mode == "macro-tps"
            else None
        ),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "decoder_source_sha256": hashlib.sha256(
            Path(__file__).with_name("marker_graph.py").read_bytes()
        ).hexdigest(),
        "raw_cnn_localization": _distribution(raw_errors),
        "raw_cnn_dense_index_error_rate": raw_wrong_indices / coarse_total,
        "reference_verified_coarse": summarize_verified_assignments(
            [record["reference_verified_coarse"] for record in per_sample],
            verified_coarse_errors,
        ),
        "reference_verified_dense": summarize_verified_assignments(
            [record["reference_verified_dense"] for record in per_sample],
            verified_dense_errors,
        ),
        "legacy_assignment_metrics_scope": (
            "Top-level coarse/dense assignment scores include unverified components; "
            "use reference_verified_coarse/dense for reference-backed quality"
        ),
        "coarse_assigned_nodes": coarse_count,
        "coarse_total_nodes": coarse_total,
        "coarse_coverage": coarse_count / coarse_total,
        "coarse_matched_localization": _distribution(errors),
        "coarse_recall_1px": sum(
            record["coarse_correct_within_1px"] for record in per_sample
        )
        / coarse_total,
        "coarse_recall_3px": sum(
            record["coarse_correct_within_3px"] for record in per_sample
        )
        / coarse_total,
        "coarse_dense_index_error_rate_among_assigned": wrong_indices
        / max(coarse_count, 1),
        "dense_assigned_nodes": dense_count,
        "dense_total_nodes": dense_total,
        "dense_coverage": dense_count / dense_total,
        "dense_matched_localization": _distribution(dense_errors),
        "dense_recall_1px": sum(
            record["dense_correct_within_1px"] for record in per_sample
        )
        / dense_total,
        "dense_recall_3px": sum(
            record["dense_correct_within_3px"] for record in per_sample
        )
        / dense_total,
        "dense_index_error_rate_among_assigned": wrong_dense_indices
        / max(dense_count, 1),
        "centroid_oracle_recall_0_5px": float(
            np.mean(np.asarray(centroid_errors) <= 0.5)
        ),
        "graph_refinement_cpu_median_ms": float(np.median(durations)),
        "index_reference": (
            "pixel-decoded ArUco IDs with two agreeing independent outside-dot probes"
            if reference_mode == "coded"
            else "UVDoc capture orientation plus observed full-grid contour/count checks"
        ),
        "captures_with_verified_reference": sum(
            record["index_reference_verified"] for record in per_sample
        ),
        "captures_with_verified_boundary_reference": (
            sum(record["index_reference_verified"] for record in per_sample)
            if reference_mode == "contour"
            else 0
        ),
        "reference_decoder_source_sha256": (
            hashlib.sha256(
                Path(__file__).with_name("coded_reference.py").read_bytes()
            ).hexdigest()
            if reference_mode == "coded"
            else None
        ),
        "confidence": "heuristic consensus/contrast, not calibrated probability",
    }
    write_json(output / "metrics.json", {"summary": summary, "per_sample": per_sample})
    return summary
