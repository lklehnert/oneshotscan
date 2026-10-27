"""Export the photo-only models and measure bounded desktop workloads."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from oneshotscan.aspect.image import prepare_aspect_inputs
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.deployment.runtime import (
    StageInputs,
    benchmark_stage,
    export_stage,
    model_resources,
)
from oneshotscan.geometry.forward_query import ImageToPaperNet
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.lighting.illumination_shadow import shadow_prior
from oneshotscan.lighting.spherical_lighting import geometry_context
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_tensor(image):
    values = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(values)[None]


class QueryEncoder(nn.Module):
    """Export the shared encoding once, with only its own parameters registered."""

    def __init__(self, model):
        super().__init__()
        self.config = model.config
        self.boundary_encoder = model.boundary_encoder
        self.image_encoder = model.image_encoder
        self.condition = model.condition
        self.local_projection = model.local_projection
        self.fine_projection = model.fine_projection
        self.spatial_refiner = model.spatial_refiner
        self.fold_detector = model.fold_detector
        self.fold_encoder = model.fold_encoder
        self.fold_projection = model.fold_projection

    def forward(self, foreground_rgb, foreground_mask):
        return ImageToPaperNet.encode(self, foreground_rgb, foreground_mask)


class QueryDecoder(nn.Module):
    """Export batched queries against cached image and boundary features."""

    def __init__(self, model):
        super().__init__()
        self.local_condition = model.local_condition
        self.coordinate = model.coordinate
        self.decoder = model.decoder
        self.register_buffer("frequencies", model.frequencies)

    def forward(self, condition, local_features, image_xy, refinement=None):
        encoding = (condition, local_features)

        if refinement is not None:
            encoding += (refinement,)

        return ImageToPaperNet.decode(self, encoding, image_xy)


def geometry_stages(scanner, photo, result):
    geometry = scanner.geometry
    boundary = geometry.boundary
    aspect = geometry.aspect
    query = geometry.grid.model
    small = cv2.resize(photo, (320, 320), interpolation=cv2.INTER_AREA)
    aspect_inputs = tuple(
        value[None]
        for value in prepare_aspect_inputs(
            photo, result["boundary"], input_size=aspect.config.input_size
        )
    )
    prepared = isolate_foreground(
        photo, result["boundary"], input_size=query.config.input_size
    )
    rgb = image_tensor(prepared.rgb)
    mask = torch.from_numpy(prepared.mask.copy())[None, None].float()
    roi_foreground = isolate_foreground(
        photo, result["boundary"], input_size=geometry.roi.config.input_size
    )
    roi_rgb = image_tensor(roi_foreground.rgb)
    roi_mask = torch.from_numpy(roi_foreground.mask.copy())[None, None].float()
    stages = [
        StageInputs(
            "boundary", boundary, (image_tensor(small),), ("photo",), ("logits",)
        ),
        StageInputs(
            "aspect",
            aspect,
            aspect_inputs,
            ("foreground_rgb", "foreground_mask", "boundary_features"),
            ("log_ratio",),
        ),
        StageInputs(
            "roi",
            geometry.roi,
            (roi_rgb, roi_mask),
            ("foreground_rgb", "foreground_mask"),
            ("heatmap",),
        ),
    ]

    if geometry.grid_backend == "recurrent":
        stages.append(
            StageInputs(
                "recurrent-mapping",
                query,
                (rgb, mask),
                ("foreground_rgb", "foreground_mask"),
                ("source_xy", "relative_shape"),
            )
        )
        return stages

    photo_queries = result["grid"]["image_query_xy"]
    homogeneous = np.c_[photo_queries, np.ones(len(photo_queries))]
    local = homogeneous @ np.linalg.inv(prepared.unit_to_photo).T
    local = local[:, :2] / local[:, 2:]
    image_xy = torch.from_numpy(np.clip(local, 0, 1).astype(np.float32))[None]
    encoder = QueryEncoder(query).cpu().eval()
    decoder = QueryDecoder(query).cpu().eval()

    with torch.inference_mode():
        encoded = encoder(rgb, mask)

    encoded_names = ("condition", "local_features")
    decoder_inputs = (*encoded[:2], image_xy)
    decoder_names = (*encoded_names, "image_xy")

    if len(encoded) == 3:
        encoded_names += ("coordinate_refinement",)
        decoder_inputs += (encoded[2],)
        decoder_names += ("coordinate_refinement",)

    return stages + [
        StageInputs(
            "query-encoder",
            encoder,
            (rgb, mask),
            ("foreground_rgb", "foreground_mask"),
            encoded_names,
        ),
        StageInputs(
            "query-decoder",
            decoder,
            decoder_inputs,
            decoder_names,
            ("paper_uv", "relative_shape"),
        ),
    ]


def raw_lighting_stage(scanner, photo):
    return StageInputs(
        "lighting-original-rgb",
        scanner.lighting.sh,
        (image_tensor(photo),),
        ("original_photo",),
        ("coefficients",),
    )


def correction_stage(scanner, result, coefficients, output_hw):
    """Construct a workload bucket without treating resized scans as new evidence."""
    started = time.perf_counter()
    source = result["restoration"].result
    image = cv2.resize(source.image, output_hw[::-1], interpolation=cv2.INTER_LINEAR)
    valid = cv2.resize(
        source.valid.astype(np.uint8), output_hw[::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    roi = cv2.resize(
        result["rectified_roi"], output_hw[::-1], interpolation=cv2.INTER_LINEAR
    )
    roi = np.clip(roi, 0, 1) * valid
    geometry, _ = geometry_context(result["grid"], output_hw)
    tensor = image_tensor(image)
    context = image_tensor(geometry)
    present = torch.from_numpy(valid)[None]

    with torch.inference_mode():
        prior, support = shadow_prior(tensor, present)

    stage = StageInputs(
        f"correction-{output_hw[0]}x{output_hw[1]}",
        scanner.lighting.correction,
        (
            tensor,
            prior,
            support,
            context,
            coefficients,
            torch.from_numpy(roi.copy())[None, None],
        ),
        ("scan_rgb", "prior", "support", "geometry", "coefficients", "roi"),
        ("field",),
    )
    return stage, {
        "cpu_preparation_ms": 1000 * (time.perf_counter() - started),
        "scope": "resizing, geometry context and observed paper prior",
        "quality_evaluation": False,
    }


def parse_bucket(value):
    try:
        height, width = map(int, value.split("x"))
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("A bucket must be HEIGHTxWIDTH") from None

    if min(height, width) < 32 or max(height, width) > 1200 or height % 8 or width % 8:
        raise argparse.ArgumentTypeError(
            "Bucket sides must be multiples of eight from 32 to 1200"
        )

    return height, width


def export_models(
    image,
    output,
    *,
    model_directory=None,
    grid_backend="forward",
    grid_checkpoint=None,
    boundary_checkpoint=None,
    roi_checkpoint=None,
    device="cpu",
    buckets=((1200, 848), (848, 1200)),
    repetitions=5,
):
    image, output = map(Path, (image, output))

    if output.exists() or output.is_symlink():
        raise FileExistsError("Deployment reports require a fresh output directory")

    if repetitions < 1 or device not in {"cpu", "cuda"}:
        raise ValueError("Profiling requires positive repetitions and cpu/cuda")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA profiling requested but unavailable")

    assets = (
        ScanModelAssets()
        if model_directory is None
        else ScanModelAssets.from_directory(model_directory)
    )
    overrides = {
        "grid": grid_checkpoint,
        "boundary": boundary_checkpoint,
        "roi": roi_checkpoint,
    }
    assets = replace(
        assets,
        **{name: Path(path) for name, path in overrides.items() if path is not None},
    )
    photo = read_rgb(image)
    scanner = PhotoScanner(assets, device=device, grid_backend=grid_backend)
    result = scanner.scan(photo)
    stages = geometry_stages(scanner, photo, result)
    lighting = raw_lighting_stage(scanner, photo)
    lighting.model.cpu().eval()

    with torch.inference_mode():
        coefficients = lighting.model(*lighting.inputs)

    stages.append(lighting)
    output.mkdir(parents=True)
    report = {
        "schema": "oneshotscan-photo-only-deployment-v2",
        "scope": "trained float graph export and desktop workload measurements",
        "capture_inputs": ["unmarked RGB photograph"],
        "input_image_sha256": sha256(image),
        "model_sha256": {**scanner.geometry.hashes, **scanner.lighting.hashes},
        "source_sha256": {
            str(path.relative_to(PROJECT)): sha256(path)
            for path in [
                Path(__file__).resolve(),
                *sorted((PROJECT / "src/oneshotscan").rglob("*.py")),
            ]
        },
        "torch_version": str(torch.__version__),
        "source_pipeline_timing_ms": result["diagnostics"]["timing_ms"],
        "mobile_latency_measured": False,
        "phone_delegate_validated": False,
        "integer_quantization_validated": False,
        "grid_backend": grid_backend,
        "query_execution": (
            "encode once, refine a paper lattice with shared recurrent updates"
            if grid_backend == "recurrent"
            else "encode once, decode cached features in batches"
        ),
        "lighting_workload": "field evaluation on resized development scans",
        "buckets": {},
        "stages": {},
    }

    def measure(stage):
        stage.model.to(device).eval()
        stage.inputs = tuple(value.to(device) for value in stage.inputs)
        timing = benchmark_stage(stage, repetitions=repetitions)
        stage.model.cpu()
        stage.inputs = tuple(value.cpu() for value in stage.inputs)
        resources = model_resources(stage)
        exported = export_stage(stage, output / (stage.name + ".onnx"))
        report["stages"][stage.name] = {
            "resources": resources,
            "desktop_latency": timing,
            "export": exported,
        }
        write_json(output / "report.json", report)
        print(
            json.dumps(
                {
                    "stage": stage.name,
                    "parameters": resources["parameters"],
                    "macs": resources["conv_linear_macs"],
                    "desktop_ms": timing["median_ms"],
                    "export_parity": exported["parity"]["result"],
                }
            ),
            flush=True,
        )

    for stage in stages:
        measure(stage)

    for bucket in buckets:
        prepared, receipt = correction_stage(scanner, result, coefficients, bucket)
        report["buckets"][f"{bucket[0]}x{bucket[1]}"] = receipt
        measure(prepared)

    report["all_exports_float_parity"] = all(
        stage["export"]["parity"]["result"] == "pass"
        for stage in report["stages"].values()
    )
    report["deployment_limit"] = (
        "Phone GPU delegate support, quantization, thermal behavior and end-to-end "
        "latency require hardware validation. MACs omit morphology and other listed "
        "operations. Correction buckets share one model's parameters."
    )
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-directory", type=Path)
    parser.add_argument(
        "--grid-backend", choices=("forward", "recurrent"), default="forward"
    )
    parser.add_argument("--grid-checkpoint", type=Path)
    parser.add_argument("--boundary-checkpoint", type=Path)
    parser.add_argument("--roi-checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bucket", action="append", type=parse_bucket)
    parser.add_argument("--repetitions", type=int, default=5)
    arguments = vars(parser.parse_args())
    arguments["buckets"] = arguments.pop("bucket") or ((1200, 848), (848, 1200))
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    export_models(**arguments)


if __name__ == "__main__":
    main()
