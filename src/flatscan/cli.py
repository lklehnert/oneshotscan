"""Reproducible command-line entry points; model dependencies are loaded lazily."""

import argparse
import json
from pathlib import Path

import numpy as np

from flatscan.data import (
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
from flatscan.grid import GridSpec
from flatscan.synthetic import generate_sample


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
    from flatscan.model import DetectorConfig
    from flatscan.train import TrainingConfig, train_detector

    detector = DetectorConfig(
        rows=arguments.rows,
        cols=arguments.cols,
        image_size=arguments.image_size,
        feature_channels=arguments.feature_channels,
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
    )
    report = train_detector(arguments.manifest, arguments.output, detector, training)
    return {
        key: report[key]
        for key in ("best_step", "best_validation", "duration_seconds", "resources")
    }


def _evaluate(arguments):
    from flatscan.model import load_checkpoint
    from flatscan.train import GridDataset, evaluate_detector, validate_checkpoint_split

    model, metadata = load_checkpoint(arguments.checkpoint)
    dataset = GridDataset(arguments.manifest, arguments.split, model.config)
    validate_checkpoint_split(metadata, dataset.entries, arguments.split)
    predictor = None
    runtime = "pytorch-cpu"

    if arguments.tflite:
        from flatscan.export import TFLiteRunner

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
    from flatscan.train import calibrate_checkpoint

    return calibrate_checkpoint(
        arguments.checkpoint,
        arguments.manifest,
        arguments.output,
        tolerance_px=arguments.tolerance,
    )


def _export(arguments):
    from flatscan.export import export_checkpoint

    return export_checkpoint(
        arguments.checkpoint,
        arguments.manifest,
        arguments.output,
        representative_count=arguments.representative_count,
        validation_count=arguments.validation_count,
        overwrite=arguments.overwrite,
    )


def _benchmark(arguments):
    from flatscan.model import load_checkpoint, model_resources
    from flatscan.train import benchmark_torch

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
    from flatscan.camera import Camera
    from flatscan.geometry import Creases
    from flatscan.grid import Observation, verify_anchors
    from flatscan.model import load_checkpoint, predict
    from flatscan.pipeline import (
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


def _geometry_benchmark(arguments):
    from flatscan.evaluation import geometry_benchmark

    return geometry_benchmark(
        arguments.manifest,
        arguments.output,
        split=arguments.split,
        output_width=arguments.width,
        checkpoint_path=arguments.checkpoint,
        filter_name=arguments.filter,
    )["summary"]


def _projected_benchmark(arguments):
    from flatscan.projected_evaluation import projected_benchmark

    return projected_benchmark(
        arguments.manifest,
        arguments.output,
        checkpoint_path=arguments.checkpoint,
        split=arguments.split,
        output_width=arguments.width,
    )["summary"]


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Indexed marker detection and classical document resampling"
    )
    commands = root.add_subparsers(dest="command", required=True)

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
        "train", help="Run bounded deterministic CPU detector training"
    )
    train.add_argument("--manifest", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--steps", type=int, default=500)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=0.002)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--threads", type=int, default=2)
    train.add_argument("--evaluation-interval", type=int, default=100)
    train.add_argument("--feature-channels", type=int, default=48)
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
