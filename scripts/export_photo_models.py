"""Export trained RGB stages and profile fixed portrait/landscape lighting buckets."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.aspect.model import aspect_features, boundary_samples
from oneshotscan.geometry.compact_grid import prepare_page
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.deployment.runtime import (
    StageInputs,
    benchmark_stage,
    export_stage,
    model_resources,
)
from oneshotscan.lighting.illumination_shadow import shadow_prior
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets
from oneshotscan.lighting.spherical_lighting import geometry_context


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[None]


def geometry_stages(scanner, photo, intrinsics, result):
    boundary = scanner.geometry.boundary
    aspect = scanner.geometry.aspect
    grid = scanner.geometry.grid.model
    small = cv2.resize(photo, (320, 320), interpolation=cv2.INTER_AREA)
    samples = boundary_samples(
        result["boundary"]["contour_xy"], result["boundary"]["corners_xy"]
    )
    features = aspect_features(samples, intrinsics, profile=aspect.config.profile)
    page, _ = prepare_page(photo, result["boundary"], input_size=grid.config.input_size)
    return [
        StageInputs(
            "boundary", boundary, (image_tensor(small),), ("photo",), ("logits",)
        ),
        StageInputs(
            "aspect",
            aspect,
            (torch.from_numpy(features)[None],),
            ("features",),
            ("log_ratio",),
        ),
        StageInputs(
            "grid",
            grid,
            (image_tensor(page),),
            ("page_rgb_mask",),
            ("xy", "relative_shape"),
        ),
    ]


def lighting_stages(scanner, result, output_hw):
    """Resize the measured RGB scan for a workload, never to claim new quality."""
    start = time.perf_counter()
    source = result["restoration"].result
    image = cv2.resize(source.image, output_hw[::-1], interpolation=cv2.INTER_LINEAR)
    valid = cv2.resize(
        source.valid.astype(np.uint8), output_hw[::-1], interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    geometry, _ = geometry_context(result["grid"], output_hw)
    tensor = image_tensor(image)
    context = image_tensor(geometry)
    present = torch.from_numpy(valid)[None, None].float()

    with torch.inference_mode():
        prior, support = shadow_prior(tensor, present[:, 0].bool())
        sh = scanner.lighting.sh.cpu().eval()
        coefficients = sh(tensor, context[:, :3], present)

    prepared_ms = 1000 * (time.perf_counter() - start)
    suffix = f"{output_hw[0]}x{output_hw[1]}"
    return [
        StageInputs(
            "lighting-" + suffix,
            sh,
            (tensor, context[:, :3], present),
            ("scan_rgb", "normals", "valid"),
            ("coefficients",),
        ),
        StageInputs(
            "correction-" + suffix,
            scanner.lighting.correction,
            (tensor, prior, support, context, coefficients),
            ("scan_rgb", "prior", "support", "geometry", "coefficients"),
            ("field",),
        ),
    ], {
        "cpu_preparation_and_sh_ms": prepared_ms,
        "scope": "resizing, geometry features, observed prior and SH; one un-warmed CPU call",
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
    intrinsics,
    output,
    *,
    device="cpu",
    grid_checkpoint=None,
    correction_checkpoint=None,
    buckets=((1200, 848), (848, 1200)),
    repetitions=5,
):
    image, intrinsics, output = map(Path, (image, intrinsics, output))

    if output.exists() or output.is_symlink():
        raise FileExistsError("Deployment reports require a fresh output directory")

    if repetitions < 1 or device not in {"cpu", "cuda"}:
        raise ValueError("Profiling requires positive repetitions and cpu/cuda")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA profiling requested but unavailable")

    photo = read_rgb(image)
    camera = np.asarray(json.loads(intrinsics.read_text()), dtype=float)
    assets = ScanModelAssets()

    if grid_checkpoint is not None:
        assets = replace(assets, grid=Path(grid_checkpoint))

    if correction_checkpoint is not None:
        assets = replace(assets, correction=Path(correction_checkpoint))

    scanner = PhotoScanner(assets, device=device)
    result = scanner.scan(photo, camera)
    stages = geometry_stages(scanner, photo, camera, result)
    output.mkdir(parents=True)
    report = {
        "schema": "oneshotscan-five-stage-deployment-v1",
        "scope": "trained float graph export and desktop workload measurements",
        "input_image_sha256": sha256(image),
        "intrinsics_sha256": sha256(intrinsics),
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
        "lighting_workload": "native field evaluation on a resized development scan, not a quality measurement",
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
        prepared, receipt = lighting_stages(scanner, result, bucket)
        report["buckets"][f"{bucket[0]}x{bucket[1]}"] = receipt

        for stage in prepared:
            measure(stage)

    report["all_exports_float_parity"] = all(
        stage["export"]["parity"]["result"] == "pass"
        for stage in report["stages"].values()
    )
    report["deployment_limit"] = (
        "Phone GPU delegate support, quantization, thermal behavior and end-to-end "
        "latency require hardware validation. MACs omit morphology and other listed operations."
    )
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--grid-checkpoint", type=Path)
    parser.add_argument("--correction-checkpoint", type=Path)
    parser.add_argument("--bucket", action="append", type=parse_bucket)
    parser.add_argument("--repetitions", type=int, default=5)
    arguments = vars(parser.parse_args())
    arguments["buckets"] = arguments.pop("bucket") or ((1200, 848), (848, 1200))
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    export_models(**arguments)


if __name__ == "__main__":
    main()
