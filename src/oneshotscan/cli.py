"""Reproducible command-line entry points; model dependencies are loaded lazily."""

import argparse
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import (
    SCHEMA_VERSION,
    Sample,
    convert_annotation_coordinates,
    load_mat_array,
    read_rgb,
    save_sample,
    subsample_indexed_grid,
    write_json,
    write_rgb,
)
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.synthetic import generate_sample


def _grid_arguments(parser):
    parser.add_argument("--rows", type=int, default=9)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--image-size", type=int, default=512)


def _generate(arguments):
    output = Path(arguments.output)

    if (output / "manifest.json").exists():
        raise FileExistsError(
            "Select a new dataset directory; an existing manifest will not be replaced"
        )

    counts = (arguments.train, arguments.validation, arguments.test)

    if min(counts) < 0 or sum(counts) < 1 or arguments.variants < 1:
        raise ValueError(
            "Split counts must be nonnegative and variants must be positive"
        )

    spec = GridSpec(arguments.rows, arguments.cols)
    entries = []
    geometry_counter = 0

    for split, geometry_count in zip(
        ("train", "validation", "test"), counts, strict=True
    ):
        for _ in range(geometry_count):
            shape_seed = arguments.seed + geometry_counter
            geometry_counter += 1

            for variant in range(arguments.variants):
                capture_seed = 100 * shape_seed + variant
                synthetic = generate_sample(
                    capture_seed,
                    spec,
                    shape_seed=shape_seed,
                    image_hw=(arguments.image_size, arguments.image_size),
                    mode=arguments.mode,
                    occlusion_probability=arguments.occlusion_probability,
                )
                sample = Sample.from_synthetic(synthetic, spec)
                identifier = f"{split}-{shape_seed:08d}-{variant:02d}"
                relative_path = f"samples/{identifier}.npz"
                save_sample(output / relative_path, sample)
                entries.append(
                    {
                        "id": identifier,
                        "geometry_id": sample.metadata["geometry_id"],
                        "path": relative_path,
                        "split": split,
                        "source_dataset": sample.metadata["source_dataset"],
                    }
                )

                if len(entries) <= 3:
                    preview = output / "previews" / identifier
                    write_rgb(preview / "markers.png", sample.image)
                    write_rgb(preview / "source.png", sample.source_rgb)
                    write_rgb(preview / "texture.png", sample.texture)

            if geometry_counter % 20 == 0:
                print(f"Generated {geometry_counter} distinct geometries", flush=True)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "synthesis": {
            "seed": arguments.seed,
            "mode": arguments.mode,
            "grid_shape": [spec.rows, spec.cols],
            "image_size": arguments.image_size,
            "variants_per_geometry": arguments.variants,
            "occlusion_probability": arguments.occlusion_probability,
            "shape_family": "developable_strip",
            "photometric_profile": "texture_shading_blur_noise_glare_registered_marker_plane",
        },
        "samples": entries,
    }
    write_json(output / "manifest.json", manifest)
    return {
        "samples": len(entries),
        "geometries": geometry_counter,
        "manifest": str(output / "manifest.json"),
    }


def _train(arguments):
    from oneshotscan.markers.model import DetectorConfig
    from oneshotscan.markers.train import TrainingConfig, train_detector

    detector = DetectorConfig(
        rows=arguments.rows,
        cols=arguments.cols,
        image_size=arguments.image_size,
        feature_channels=arguments.feature_channels,
        architecture=arguments.architecture,
        confidence_output=arguments.confidence_output,
        heatmap_floor=arguments.heatmap_floor,
        anchor_guidance=arguments.anchor_guidance,
        topology_output=arguments.topology_output,
        reference_tokens=arguments.reference_tokens,
        global_image_size=arguments.global_image_size,
        use_offsets=not arguments.no_offsets,
        use_topology=not arguments.no_topology,
    )
    training = TrainingConfig(
        steps=arguments.steps,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        seed=arguments.seed,
        threads=arguments.threads,
        evaluation_interval=arguments.evaluation_interval,
        device=arguments.device,
        gpu_memory_fraction=arguments.gpu_memory_fraction,
        selection_metric=arguments.selection_metric,
        augment=arguments.augment,
        photometric_augment=arguments.photometric_augment,
        initial_checkpoint=arguments.initial_checkpoint,
        quantization_aware=arguments.quantization_aware,
        peak_margin_weight=arguments.peak_margin_weight,
        freeze_batch_norm=arguments.freeze_batch_norm,
        native_input=arguments.native_input,
        accumulation_steps=arguments.accumulation_steps,
        allow_resolution_change=arguments.allow_resolution_change,
        scale_context_with_resolution=arguments.scale_context_with_resolution,
        initialize_global_detail=arguments.initialize_global_detail,
    )

    if training.scale_context_with_resolution:
        from dataclasses import replace

        from oneshotscan.markers.model import load_checkpoint
        from oneshotscan.markers.resolution import scaled_context_dilations

        initial, _ = load_checkpoint(training.initial_checkpoint)
        detector = replace(
            detector,
            context_dilations=scaled_context_dilations(
                initial.config.context_dilations,
                initial.config.image_size,
                detector.image_size,
            ),
        )

    report = train_detector(arguments.manifest, arguments.output, detector, training)
    return {
        key: report[key]
        for key in ("best_step", "best_validation", "duration_seconds", "resources")
    }


def _evaluate(arguments):
    from oneshotscan.markers.model import load_checkpoint
    from oneshotscan.markers.train import (
        GridDataset,
        evaluate_detector,
        validate_checkpoint_split,
    )

    model, metadata = load_checkpoint(arguments.checkpoint)
    dataset = GridDataset(
        arguments.manifest,
        arguments.split,
        model.config,
        native_input=metadata.get("training", {}).get("native_input", False),
    )
    validate_checkpoint_split(metadata, dataset.entries, arguments.split)
    predictor = None
    runtime = "pytorch-cpu"

    if arguments.tflite:
        from oneshotscan.markers.export import TFLiteRunner

        runner = TFLiteRunner(arguments.tflite)

        def predictor(image):
            return runner.predict(image, model.config)

        runtime = "tensorflow-lite-int8-cpu"

    report = evaluate_detector(
        model,
        dataset,
        threshold=arguments.threshold,
        tolerance_px=arguments.tolerance,
        predictor=predictor,
    )
    report["split"] = arguments.split
    report["runtime"] = runtime
    report["training_data_kind"] = metadata.get("training_data_kind", "unspecified")
    write_json(arguments.output, report)
    return report["summary"]


def _calibrate(arguments):
    from oneshotscan.markers.train import calibrate_checkpoint

    return calibrate_checkpoint(
        arguments.checkpoint,
        arguments.manifest,
        arguments.output,
        tolerance_px=arguments.tolerance,
    )


def _export(arguments):
    from oneshotscan.markers.export import export_checkpoint

    return export_checkpoint(
        arguments.checkpoint,
        arguments.manifest,
        arguments.output,
        representative_count=arguments.representative_count,
        validation_count=arguments.validation_count,
        augment_representatives=arguments.augment_representatives,
        overwrite=arguments.overwrite,
    )


def _benchmark(arguments):
    from oneshotscan.markers.model import load_checkpoint, model_resources
    from oneshotscan.markers.train import benchmark_torch

    model, _ = load_checkpoint(arguments.checkpoint)
    report = {
        "resources": model_resources(model),
        "latency": benchmark_torch(
            model, repeats=arguments.repeats, threads=arguments.threads
        ),
    }
    write_json(arguments.output, report)
    return report


def _infer(arguments):
    from oneshotscan.geometry.camera import Camera
    from oneshotscan.geometry.interpolation import Creases
    from oneshotscan.geometry.grid import Observation, verify_anchors
    from oneshotscan.markers.model import load_checkpoint, predict
    from oneshotscan.pipeline.restoration import (
        node_overlay,
        restore_material,
        restore_projected,
        save_restoration,
    )

    image = read_rgb(arguments.image)
    source = read_rgb(arguments.source)

    if image.shape != source.shape:
        raise ValueError(
            "Marker and original RGB planes must have identical registered dimensions"
        )

    model, metadata = load_checkpoint(arguments.checkpoint)

    if metadata.get("mode") != arguments.mode:
        raise ValueError(
            "Requested acquisition mode disagrees with checkpoint index semantics"
        )

    prediction = predict(model, image)
    confidence = prediction["confidence"].copy()
    confidence[confidence < arguments.threshold] = 0.0
    observation = Observation(model.config.spec, prediction["xy"], confidence)
    anchors = json.loads(Path(arguments.anchors).read_text(encoding="utf-8"))
    observation = verify_anchors(
        observation,
        np.asarray(anchors["indices"]),
        np.asarray(anchors["xy"]),
        tolerance_px=arguments.anchor_tolerance,
    )

    if arguments.mode == "projected":
        if (
            not arguments.camera
            or not arguments.projector
            or not arguments.projector_grid
        ):
            raise ValueError(
                "Projected mode requires camera, projector, and projector-grid JSON calibration"
            )

        camera = Camera.from_dict(json.loads(Path(arguments.camera).read_text()))
        projector = Camera.from_dict(json.loads(Path(arguments.projector).read_text()))
        projector_xy = np.asarray(
            json.loads(Path(arguments.projector_grid).read_text())
        )
        restoration = restore_projected(
            source,
            observation,
            camera,
            projector,
            projector_xy,
            arguments.width,
            min_confidence=arguments.threshold,
            filter_name=arguments.filter,
        )
    else:
        creases = None

        if arguments.creases:
            value = json.loads(Path(arguments.creases).read_text())
            creases = Creases(
                np.asarray(value["horizontal"], bool),
                np.asarray(value["vertical"], bool),
            )

        height = arguments.height or round(
            arguments.width * arguments.paper_height / arguments.paper_width
        )
        restoration = restore_material(
            source,
            observation,
            (height, arguments.width),
            method=arguments.method,
            smoothing=arguments.smoothing,
            min_confidence=arguments.threshold,
            creases=creases,
            filter_name=arguments.filter,
        )

    save_restoration(arguments.output, restoration)
    write_rgb(
        Path(arguments.output) / "detected-nodes.png",
        node_overlay(image, prediction["xy"], confidence),
    )
    return restoration.diagnostics


def _import_grid(arguments):
    image = read_rgb(arguments.image)
    source = read_rgb(arguments.source)
    annotation = load_mat_array(arguments.annotation, arguments.key)

    if arguments.layout == "channels-first":
        annotation = np.moveaxis(annotation, 0, -1)

    if arguments.transpose_grid:
        annotation = annotation.transpose(1, 0, 2)

    converted = convert_annotation_coordinates(
        annotation,
        (arguments.reference_height, arguments.reference_width),
        image.shape[:2],
        convention=arguments.coordinate_convention,
        order=arguments.coordinate_order,
    )
    spec = GridSpec(arguments.rows, arguments.cols)
    xy, selected_rows, selected_cols = subsample_indexed_grid(converted, spec)
    visible = (
        np.isfinite(xy).all(axis=-1)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] <= image.shape[1] - 1)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] <= image.shape[0] - 1)
    )
    metadata = {
        "geometry_id": arguments.geometry_id,
        "source_dataset": arguments.dataset,
        "mode": "material",
        "marker_input": True,
        "marker_channel": "operator_supplied_registered_marker_image",
        "annotation_key": arguments.key,
        "annotation_coordinate_convention": arguments.coordinate_convention,
        "annotation_coordinate_order": arguments.coordinate_order,
        "source_grid_shape": list(annotation.shape[:2]),
        "selected_rows": selected_rows.tolist(),
        "selected_cols": selected_cols.tolist(),
        "nominal_grid_assumption": "regular; physical boundary offsets not supplied",
        "visibility_source": "finite_in_frame_assumption",
    }
    sample = Sample(spec, image, source, xy, visible, metadata)
    save_sample(arguments.output, sample)
    return {
        "nodes": spec.count,
        "in_frame_nodes": int(visible.sum()),
        "output": arguments.output,
    }


def _uvdoc_protocol(arguments):
    from oneshotscan.data.uvdoc import create_protocol

    protocol = create_protocol(arguments.index, arguments.output)
    return {"protocol": arguments.output, "counts": protocol["counts"]}


def _uvdoc_download(arguments):
    from oneshotscan.data.uvdoc import download_captures

    return download_captures(
        arguments.protocol,
        arguments.output,
        splits=tuple(arguments.splits),
        budget_bytes=round(arguments.budget_mib * 1024**2),
        existing_roots=tuple(Path(root) for root in arguments.reuse),
        allow_test=arguments.allow_test,
    )


def _uvdoc_code_import(arguments):
    from oneshotscan.markers.coded_data import prepare_coded_uvdoc

    return prepare_coded_uvdoc(arguments.manifest, arguments.raw, arguments.output)


def _uvdoc_virtual_import(arguments):
    from oneshotscan.markers.virtual_uv import prepare_virtual_development

    return prepare_virtual_development(
        arguments.manifest,
        arguments.raw,
        arguments.appearance,
        arguments.output,
        split=arguments.split,
        hierarchical_anchors=arguments.hierarchical_anchors,
    )


def _uvdoc_quality(arguments):
    from oneshotscan.markers.quality import evaluate_uv_graph

    return evaluate_uv_graph(
        arguments.checkpoint,
        arguments.manifest,
        arguments.raw,
        arguments.output,
        split=arguments.split,
        device=arguments.device,
        allow_test=arguments.allow_test,
        tflite_path=arguments.tflite,
        reference_mode=arguments.reference_mode,
        constrain_references=arguments.constrain_references,
        inference_input=arguments.inference_input,
        input_frame=arguments.input_frame,
        centroid_mode=arguments.centroid_mode,
        direction_mode=arguments.direction_mode,
    )


def _infer_uvdoc(arguments):
    if not arguments.canonical_orientation and arguments.capture_rotation is None:
        raise ValueError(
            "UVDoc profile requires externally known capture orientation "
            "or explicit --capture-rotation"
        )

    if arguments.canonical_orientation and arguments.capture_rotation not in {
        None,
        "0",
    }:
        raise ValueError("Use either known canonical orientation or capture rotation")

    if arguments.capture_rotation == "auto" and arguments.reference_mode != "coded":
        raise ValueError("Automatic capture orientation requires coded references")

    from oneshotscan.markers.paper_formats import (
        canonical_capture,
        capture_quarter_turns,
        page_output,
        restoration_in_capture_frame,
    )

    page = page_output(
        paper=arguments.paper,
        width_mm=arguments.paper_width_mm,
        height_mm=arguments.paper_height_mm,
        dpi=arguments.dpi,
        orientation=arguments.paper_orientation,
        width=arguments.width,
        height=arguments.height,
    )

    if arguments.extent == "interior" and page.size_mm is not None:
        raise ValueError("Declared full-sheet dimensions require --extent page")

    if arguments.illumination_checkpoint and not arguments.normalize_illumination:
        raise ValueError("A lighting checkpoint requires --normalize-illumination")

    from oneshotscan.markers.framing import framing_receipt, predict_marker_image
    from oneshotscan.markers.model import load_checkpoint, predict
    from oneshotscan.pipeline.restoration import save_restoration
    from oneshotscan.markers.quality import refine_uv_prediction
    from oneshotscan.markers.uv_pipeline import restore_uv_material
    from oneshotscan.data.uvdoc import interior_lattice

    output = Path(arguments.output)

    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Inference output must be new or verified empty")

    image = read_rgb(arguments.image)
    source = read_rgb(arguments.source)

    if image.shape != source.shape:
        raise ValueError("UV and original RGB need registered dimensions and page pose")

    original_source = source
    turns, orientation = capture_quarter_turns(image, arguments.capture_rotation)
    image = canonical_capture(image, turns)
    source = canonical_capture(source, turns)
    model, metadata = load_checkpoint(arguments.checkpoint)

    if metadata.get("mode") != "material":
        raise ValueError("UVDoc profile requires material-coordinate detector indices")

    if arguments.tflite:
        from oneshotscan.markers.export import TFLiteRunner

        runner = TFLiteRunner(arguments.tflite)

        def predictor(pixels):
            return runner.predict(pixels, model.config)

    else:

        def predictor(pixels):
            return predict(model, pixels)

    prediction = predict_marker_image(
        predictor,
        image,
        input_frame=arguments.input_frame,
        topology_output=model.config.topology_output,
    )
    rows, columns = interior_lattice(model.config.spec)
    graph, _, _ = refine_uv_prediction(
        image,
        prediction,
        model.config.spec,
        rows,
        columns,
        prediction_hw=image.shape[:2],
        orientation_verified=True,
        reference_mode=arguments.reference_mode,
        constrain_references=arguments.constrain_references,
        centroid_mode=arguments.centroid_mode,
        direction_mode=arguments.direction_mode,
    )
    graph.diagnostics["input_framing"] = framing_receipt(arguments.input_frame)
    restored = restore_uv_material(
        source,
        graph,
        rows,
        columns,
        page.output_hw,
        marker_hw=image.shape[:2],
        marker_image=image,
        extent=arguments.extent,
        filter_name=arguments.filter,
    )
    restored = restoration_in_capture_frame(
        restored, original_source, turns, filter_name=arguments.filter
    )
    restored.diagnostics.update(
        paper_output=page.receipt(),
        capture_orientation=orientation,
    )
    graph.diagnostics["capture_orientation"] = orientation
    graph.diagnostics["working_frame"] = "upright material-reference frame"
    save_restoration(output, restored)

    if page.dpi is not None:
        from PIL import Image

        scan_path = output / "restored.png"

        with Image.open(scan_path) as saved:
            saved.copy().save(scan_path, dpi=(page.dpi, page.dpi))

    write_json(output / "marker-graph.json", graph.diagnostics)
    report = dict(restored.diagnostics)

    if arguments.normalize_illumination:
        from oneshotscan.lighting.illumination import (
            IlluminationConfig,
            normalize_scan_file,
        )

        report["illumination_postprocessing"] = normalize_scan_file(
            output / "restored.png",
            output / "photometric",
            valid_path=output / "valid.png",
            config=IlluminationConfig(max_gain=arguments.illumination_max_gain),
            checkpoint_path=arguments.illumination_checkpoint,
        )

    return report


def _normalize_illumination(arguments):
    from oneshotscan.lighting.illumination import (
        IlluminationConfig,
        normalize_scan_file,
    )

    return normalize_scan_file(
        arguments.image,
        arguments.output,
        valid_path=arguments.valid,
        config=IlluminationConfig(max_gain=arguments.max_gain),
        checkpoint_path=arguments.checkpoint,
    )


def _uvdoc_restoration(arguments):
    from oneshotscan.markers.uv_evaluation import evaluate_uv_restoration

    return evaluate_uv_restoration(
        arguments.manifest,
        arguments.raw,
        arguments.predictions,
        arguments.output,
        split=arguments.split,
        allow_test=arguments.allow_test,
    )


def _uvdoc_import(arguments):
    from oneshotscan.data.uvdoc import import_captures

    return import_captures(
        arguments.protocol,
        arguments.raw,
        arguments.output,
        spec=GridSpec(arguments.rows, arguments.cols),
        image_size=arguments.image_size,
        splits=tuple(arguments.splits),
        allow_test=arguments.allow_test,
    )


def _geometry_benchmark(arguments):
    from oneshotscan.markers.evaluation import geometry_benchmark

    return geometry_benchmark(
        arguments.manifest,
        arguments.output,
        split=arguments.split,
        output_width=arguments.width,
        checkpoint_path=arguments.checkpoint,
        filter_name=arguments.filter,
    )["summary"]


def _projected_benchmark(arguments):
    from oneshotscan.markers.projected_evaluation import projected_benchmark

    return projected_benchmark(
        arguments.manifest,
        arguments.output,
        checkpoint_path=arguments.checkpoint,
        split=arguments.split,
        output_width=arguments.width,
    )["summary"]


def _scan(arguments):
    import os
    import torch

    from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets, save_scan

    output = Path(arguments.output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Scan output requires a fresh directory")

    intrinsics_path = Path(arguments.intrinsics)

    if intrinsics_path.suffix.lower() == ".json":
        intrinsics = np.asarray(json.loads(intrinsics_path.read_text()), dtype=float)
    else:
        intrinsics = np.load(intrinsics_path, allow_pickle=False)

    directory = os.environ.get("ONESHOTSCAN_MODELS")
    assets = (
        ScanModelAssets.from_directory(directory) if directory else ScanModelAssets()
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scanner = PhotoScanner(assets, device=device)
    result = scanner.scan(read_rgb(arguments.image), intrinsics)
    save_scan(output, result)
    return result["diagnostics"]


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Ordinary-photo document geometry and illumination correction"
    )
    commands = root.add_subparsers(dest="command", required=True)

    scan = commands.add_parser(
        "scan", help="Scan one unmarked RGB photo using only its camera intrinsics"
    )
    scan.add_argument("--image", required=True)
    scan.add_argument(
        "--intrinsics", required=True, help="3x3 matrix in image pixels, NPY or JSON"
    )
    scan.add_argument("--output", required=True, help="New output directory")
    scan.set_defaults(handler=_scan)

    generate = commands.add_parser(
        "generate", help="Render geometry-disjoint synthetic samples"
    )
    generate.add_argument("--output", required=True)
    generate.add_argument("--train", type=int, default=128)
    generate.add_argument("--validation", type=int, default=24)
    generate.add_argument("--test", type=int, default=24)
    generate.add_argument("--variants", type=int, default=1)
    generate.add_argument("--seed", type=int, default=1000)
    generate.add_argument(
        "--mode", choices=("material", "projected"), default="material"
    )
    generate.add_argument("--occlusion-probability", type=float, default=0.35)
    _grid_arguments(generate)
    generate.set_defaults(handler=_generate)

    train = commands.add_parser(
        "train", help="Run bounded CPU/GPU detector quality training"
    )
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--steps", type=int, default=500)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--accumulation-steps", type=int, default=1)
    train.add_argument(
        "--native-input",
        action="store_true",
        help="Load original marker PNGs rather than upscale stored sample images",
    )
    train.add_argument(
        "--allow-resolution-change",
        action="store_true",
        help="Explicitly transfer same-manifest weights to a different native input size",
    )
    train.add_argument(
        "--scale-context-with-resolution",
        action="store_true",
        help="Scale initializer dilations by input-size ratio during explicit resolution transfer",
    )
    train.add_argument(
        "--global-image-size",
        type=int,
        help="Keep page context at this size and add a separate native-detail stem",
    )
    train.add_argument(
        "--initialize-global-detail",
        action="store_true",
        help="Explicitly initialize a detail branch from the same-manifest predictor",
    )
    train.add_argument("--learning-rate", type=float, default=0.002)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--evaluation-interval", type=int, default=100)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--gpu-memory-fraction", type=float, default=0.6)
    train.add_argument(
        "--selection-metric",
        choices=(
            "raw_visible_median_px",
            "raw_visible_p95_px",
            "worst_photometric_p95_px",
            "worst_photometric_failure_rate_3px",
            "worst_photometric_pitch_relative_p95",
        ),
        default="raw_visible_p95_px",
    )
    train.add_argument("--feature-channels", type=int, default=48)
    train.add_argument(
        "--architecture", choices=("legacy", "pyramid"), default="legacy"
    )
    train.add_argument(
        "--confidence-output", choices=("logits", "probability"), default="logits"
    )
    train.add_argument(
        "--topology-output",
        choices=("global", "local-pitch", "dense-pitch"),
        default="global",
    )
    train.add_argument("--anchor-guidance", action="store_true")
    train.add_argument(
        "--reference-tokens",
        action="store_true",
        help="Encode pixel-decoded reference IDs in the detector marker input",
    )
    train.add_argument("--heatmap-floor", type=float)
    train.add_argument("--freeze-batch-norm", action="store_true")
    train.add_argument("--initial-checkpoint")
    train.add_argument("--quantization-aware", action="store_true")
    train.add_argument("--peak-margin-weight", type=float, default=0.0)
    train.add_argument(
        "--photometric-augment",
        action="store_true",
        help="Apply train-only exposure and mild blur perturbations without geometry changes",
    )
    train.add_argument("--augment", action="store_true")
    train.add_argument("--no-offsets", action="store_true")
    train.add_argument("--no-topology", action="store_true")
    _grid_arguments(train)
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser(
        "evaluate", help="Measure indexed detector performance on a declared split"
    )
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument(
        "--tflite", help="Evaluate the integer artifact instead of PyTorch"
    )
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--threshold", type=float, default=0.5)
    evaluate.add_argument("--tolerance", type=float, default=3.0)
    evaluate.set_defaults(handler=_evaluate)

    calibrate = commands.add_parser(
        "calibrate", help="Fit confidence calibration on validation data only"
    )
    calibrate.add_argument("--checkpoint", required=True)
    calibrate.add_argument("--manifest", required=True)
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--tolerance", type=float, default=3.0)
    calibrate.set_defaults(handler=_calibrate)

    export = commands.add_parser(
        "export", help="Validate ONNX and full-integer TFLite exports"
    )
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--manifest", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--representative-count", type=int, default=64)
    export.add_argument("--validation-count", type=int, default=8)
    export.add_argument("--augment-representatives", action="store_true")
    export.add_argument("--overwrite", action="store_true")
    export.set_defaults(handler=_export)

    benchmark = commands.add_parser(
        "benchmark", help="Measure CPU model-forward latency and resources"
    )
    benchmark.add_argument("--checkpoint", required=True)
    benchmark.add_argument("--output", required=True)
    benchmark.add_argument("--threads", type=int, default=2)
    benchmark.add_argument("--repeats", type=int, default=30)
    benchmark.set_defaults(handler=_benchmark)

    infer = commands.add_parser(
        "infer", help="Restore registered original RGB using identified grid anchors"
    )
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--image", required=True, help="Registered marker RGB image")
    infer.add_argument("--source", required=True, help="Original RGB image to resample")
    infer.add_argument(
        "--anchors",
        required=True,
        help="Independent nominal-index and image-coordinate JSON",
    )
    infer.add_argument("--output", required=True)
    infer.add_argument("--mode", required=True, choices=("material", "projected"))
    infer.add_argument("--width", type=int, default=1024)
    infer.add_argument("--height", type=int)
    infer.add_argument("--paper-width", type=float, default=210.0)
    infer.add_argument("--paper-height", type=float, default=297.0)
    infer.add_argument("--threshold", type=float, default=0.5)
    infer.add_argument("--anchor-tolerance", type=float, default=5.0)
    infer.add_argument("--smoothing", type=float, default=0.15)
    infer.add_argument(
        "--method", choices=("bilinear", "tps", "cell-homography"), default="bilinear"
    )
    infer.add_argument(
        "--filter", choices=("bilinear", "anisotropic"), default="bilinear"
    )
    infer.add_argument("--creases")
    infer.add_argument("--camera")
    infer.add_argument("--projector")
    infer.add_argument("--projector-grid")
    infer.set_defaults(handler=_infer)

    protocol = commands.add_parser(
        "uvdoc-protocol", help="Freeze raw UVDoc session splits before training"
    )
    protocol.add_argument("--index", required=True)
    protocol.add_argument("--output", required=True)
    protocol.set_defaults(handler=_uvdoc_protocol)

    download = commands.add_parser(
        "uvdoc-download", help="Fetch selected raw captures with a byte budget"
    )
    download.add_argument("--protocol", required=True)
    download.add_argument("--output", required=True)
    download.add_argument("--budget-mib", type=float, required=True)
    download.add_argument("--reuse", nargs="*", default=[])
    download.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        default=["train", "validation"],
    )
    download.add_argument("--allow-test", action="store_true")
    download.set_defaults(handler=_uvdoc_download)

    coded_import = commands.add_parser(
        "uvdoc-code-import",
        help="Render virtual coded references on UVDoc development captures",
    )
    coded_import.add_argument("--manifest", required=True)
    coded_import.add_argument("--raw", required=True)
    coded_import.add_argument("--output", required=True)
    coded_import.set_defaults(handler=_uvdoc_code_import)

    virtual_import = commands.add_parser(
        "uvdoc-virtual-import",
        help="Render train-derived marker patterns on UVDoc development geometry",
    )
    virtual_import.add_argument("--manifest", required=True)
    virtual_import.add_argument("--raw", required=True)
    virtual_import.add_argument("--appearance", required=True)
    virtual_import.add_argument("--output", required=True)
    virtual_import.add_argument(
        "--split",
        choices=("train", "validation", "development"),
        default="validation",
    )
    virtual_import.add_argument("--hierarchical-anchors", action="store_true")
    virtual_import.set_defaults(handler=_uvdoc_virtual_import)

    quality = commands.add_parser(
        "uvdoc-quality", help="Evaluate UV centroids and original dense-grid indexing"
    )
    quality.add_argument("--checkpoint", required=True)
    quality.add_argument("--manifest", required=True)
    quality.add_argument("--raw", required=True)
    quality.add_argument("--output", required=True)
    quality.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    quality.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    quality.add_argument(
        "--inference-input", choices=("native", "sample"), default="native"
    )
    quality.add_argument("--tflite")
    quality.add_argument(
        "--input-frame", choices=("native", "uvdoc-canvas"), default="native"
    )
    quality.add_argument(
        "--centroid-mode", choices=("peaks", "components"), default="peaks"
    )
    quality.add_argument(
        "--direction-mode", choices=("neural", "macro-tps"), default="neural"
    )
    quality.add_argument(
        "--reference-mode", choices=("contour", "coded"), default="contour"
    )
    quality.add_argument(
        "--constrain-references",
        action="store_true",
        help="Repair inconsistent coded-grid edges when geometry and reference support improve",
    )
    quality.add_argument("--allow-test", action="store_true")
    quality.set_defaults(handler=_uvdoc_quality)

    uv_infer = commands.add_parser(
        "infer-uvdoc", help="Restore the complete observed UV material-grid page"
    )
    uv_infer.add_argument("--checkpoint", required=True)
    uv_infer.add_argument("--image", required=True, help="Native UV marker RGB frame")
    uv_infer.add_argument("--source", required=True, help="Registered clean RGB frame")
    uv_infer.add_argument("--output", required=True)
    uv_infer.add_argument("--tflite")
    uv_infer.add_argument(
        "--extent",
        choices=("page", "interior"),
        default="page",
        help="Complete observed page (default), or explicit legacy interior crop",
    )
    uv_infer.add_argument(
        "--input-frame", choices=("native", "uvdoc-canvas"), default="native"
    )
    uv_infer.add_argument(
        "--centroid-mode", choices=("peaks", "components"), default="peaks"
    )
    uv_infer.add_argument(
        "--direction-mode", choices=("neural", "macro-tps"), default="neural"
    )
    uv_infer.add_argument(
        "--reference-mode", choices=("contour", "coded"), default="contour"
    )
    uv_infer.add_argument(
        "--constrain-references",
        action="store_true",
        help="Repair inconsistent coded-grid edges when geometry and reference support improve",
    )
    uv_infer.add_argument("--canonical-orientation", action="store_true")
    uv_infer.add_argument(
        "--capture-rotation",
        choices=("auto", "0", "90", "180", "270"),
        help="Undo the declared clockwise capture rotation; auto uses decoded IDs",
    )
    uv_infer.add_argument("--width", type=int, help="Pixel width; default 601")
    uv_infer.add_argument("--height", type=int, help="Pixel height; default 881")
    from oneshotscan.markers.paper_formats import PAPER_MM

    uv_infer.add_argument("--paper", type=str.lower, choices=tuple(PAPER_MM))
    uv_infer.add_argument("--paper-width-mm", type=float)
    uv_infer.add_argument("--paper-height-mm", type=float)
    uv_infer.add_argument(
        "--dpi", type=float, help="DPI for declared paper; default 150"
    )
    uv_infer.add_argument("--paper-orientation", choices=("portrait", "landscape"))
    uv_infer.add_argument(
        "--filter", choices=("bilinear", "anisotropic"), default="bilinear"
    )
    uv_infer.add_argument(
        "--normalize-illumination",
        action="store_true",
        help="Save a separate white-paper lighting correction in photometric/",
    )
    uv_infer.add_argument("--illumination-max-gain", type=float, default=8.0)
    uv_infer.add_argument(
        "--illumination-checkpoint",
        help="Trained lighting U-Net checkpoint; otherwise use the classical envelope",
    )
    uv_infer.set_defaults(handler=_infer_uvdoc)

    illumination = commands.add_parser(
        "normalize-illumination", help="Normalize lighting in an existing scan"
    )
    illumination.add_argument("--image", required=True)
    illumination.add_argument("--valid", help="Optional binary validity PNG")
    illumination.add_argument("--output", required=True)
    illumination.add_argument("--max-gain", type=float, default=8.0)
    illumination.add_argument(
        "--checkpoint", help="Optional trained illumination U-Net checkpoint"
    )
    illumination.set_defaults(handler=_normalize_illumination)

    restoration = commands.add_parser(
        "uvdoc-restoration",
        help="Measure real interior mapping and source-pixel restoration",
    )
    restoration.add_argument("--manifest", required=True)
    restoration.add_argument("--raw", required=True)
    restoration.add_argument("--predictions", required=True)
    restoration.add_argument("--output", required=True)
    restoration.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    restoration.add_argument("--allow-test", action="store_true")
    restoration.set_defaults(handler=_uvdoc_restoration)

    real_import = commands.add_parser(
        "uvdoc-import", help="Import real UVDoc interior markers and dense grids"
    )
    real_import.add_argument("--protocol", required=True)
    real_import.add_argument("--raw", required=True)
    real_import.add_argument("--output", required=True)
    real_import.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        default=["train", "validation"],
    )
    real_import.add_argument("--allow-test", action="store_true")
    _grid_arguments(real_import)
    real_import.set_defaults(handler=_uvdoc_import)

    importer = commands.add_parser(
        "import-grid",
        help="Import actual marker images with explicit MAT coordinate conventions",
    )
    importer.add_argument("--image", required=True)
    importer.add_argument("--source", required=True)
    importer.add_argument("--annotation", required=True)
    importer.add_argument("--key", required=True)
    importer.add_argument("--geometry-id", required=True)
    importer.add_argument("--dataset", required=True)
    importer.add_argument("--output", required=True)
    importer.add_argument("--reference-width", type=int, required=True)
    importer.add_argument("--reference-height", type=int, required=True)
    importer.add_argument("--coordinate-order", choices=("xy", "yx"), required=True)
    importer.add_argument(
        "--coordinate-convention",
        choices=(
            "zero-center",
            "one-center",
            "pixel-edge",
            "normalized-endpoints",
            "normalized-edges",
        ),
        required=True,
    )
    importer.add_argument(
        "--layout", choices=("channels-last", "channels-first"), default="channels-last"
    )
    importer.add_argument("--transpose-grid", action="store_true")
    _grid_arguments(importer)
    importer.set_defaults(handler=_import_grid)

    geometry = commands.add_parser(
        "geometry-benchmark",
        help="Evaluate synthetic geometry with explicitly labeled oracle references",
    )
    geometry.add_argument("--manifest", required=True)
    geometry.add_argument("--output", required=True)
    geometry.add_argument("--split", choices=("validation", "test"), default="test")
    geometry.add_argument("--width", type=int, default=256)
    geometry.add_argument("--checkpoint")
    geometry.add_argument(
        "--filter", choices=("bilinear", "anisotropic"), default="bilinear"
    )
    geometry.set_defaults(handler=_geometry_benchmark)
    projected = commands.add_parser(
        "projected-benchmark",
        help="Measure calibrated projected-grid reconstruction and rejection rates",
    )
    projected.add_argument("--manifest", required=True)
    projected.add_argument("--output", required=True)
    projected.add_argument("--checkpoint")
    projected.add_argument("--split", choices=("validation", "test"), default="test")
    projected.add_argument("--width", type=int, default=256)
    projected.set_defaults(handler=_projected_benchmark)
    return root


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)

    try:
        report = arguments.handler(arguments)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser().error(str(error))

    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0
