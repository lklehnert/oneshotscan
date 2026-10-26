"""Measure cached coordinate-network workloads before model selection."""

import argparse
import json
from pathlib import Path

import torch

from export_photo_models import QueryDecoder, QueryEncoder
from oneshotscan.data.io import write_json
from oneshotscan.deployment.runtime import (
    StageInputs,
    benchmark_stage,
    model_resources,
)
from oneshotscan.geometry.forward_query import ForwardQueryConfig, ImageToPaperNet


VARIANTS = {
    "query-256": ForwardQueryConfig(),
    "pyramid-256": ForwardQueryConfig(pyramid_context=True),
    "spatial-256": ForwardQueryConfig(pyramid_context=True, spatial_refinement=True),
    "spatial-512": ForwardQueryConfig(
        input_size=512, pyramid_context=True, spatial_refinement=True
    ),
    "spatial-fold-512": ForwardQueryConfig(
        input_size=512,
        pyramid_context=True,
        spatial_refinement=True,
        fold_latent=64,
    ),
}


def coordinate_stages(model, rgb, mask, queries):
    encoder = QueryEncoder(model).eval()
    decoder = QueryDecoder(model).eval()

    with torch.inference_mode():
        encoding = encoder(rgb, mask)

    encoder_names = ("condition", "local_features")
    decoder_names = (*encoder_names, "image_xy")
    decoder_inputs = (*encoding[:2], queries)

    if len(encoding) == 3:
        encoder_names += ("coordinate_refinement",)
        decoder_names += ("coordinate_refinement",)
        decoder_inputs += (encoding[2],)

    return [
        StageInputs(
            "cached-encoder",
            encoder,
            (rgb, mask),
            ("foreground_rgb", "foreground_mask"),
            encoder_names,
        ),
        StageInputs(
            "query-decoder",
            decoder,
            decoder_inputs,
            decoder_names,
            ("paper_uv", "relative_shape"),
        ),
        StageInputs(
            "combined-network",
            model,
            (rgb, mask, queries),
            ("foreground_rgb", "foreground_mask", "image_xy"),
            ("paper_uv", "relative_shape"),
        ),
    ]


def profile_variant(config, device, *, queries=4352, repetitions=10):
    torch.manual_seed(827)
    model = ImageToPaperNet(config).to(device).eval()
    rgb = torch.rand(1, 3, config.input_size, config.input_size, device=device)
    mask = torch.ones(1, 1, config.input_size, config.input_size, device=device)
    coordinates = torch.rand(1, queries, 2, device=device)
    reports = {}

    for stage in coordinate_stages(model, rgb, mask, coordinates):
        reports[stage.name] = {
            "resources": model_resources(stage),
            "desktop_runtime": benchmark_stage(stage, repetitions=repetitions),
        }

    encoder = reports["cached-encoder"]["resources"]
    decoder = reports["query-decoder"]["resources"]
    combined = reports["combined-network"]["resources"]

    for quantity in ("parameters", "parameter_bytes", "conv_linear_macs"):
        if encoder[quantity] + decoder[quantity] != combined[quantity]:
            raise AssertionError(f"Cached-stage partition mismatch: {quantity}")

    return reports


def profile(output, *, device="cuda", queries=4352, repetitions=10):
    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Resource profiling requires a fresh output path")

    if type(queries) is not int or queries < 1:
        raise ValueError("Resource profiling needs a positive query count")

    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Resource profiling needs a positive repetition count")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA profiling is unavailable")

    torch.set_num_threads(2)

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)

    result = {
        "schema": "oneshotscan-coordinate-resource-profile-v1",
        "weights": "random initialization; resource accounting only",
        "queries": queries,
        "scope": "coordinate network only; cached encoder and batched decoder",
        "excluded_pipeline_work": [
            "boundary and aspect models",
            "external ROI prediction and sampling",
            "foreground isolation and classical map fitting",
            "source-pixel resampling and illumination correction",
        ],
        "phone_latency_measured": False,
        "variants": {},
    }

    for name, config in VARIANTS.items():
        result["variants"][name] = profile_variant(
            config, device, queries=queries, repetitions=repetitions
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--queries", type=int, default=4352)
    parser.add_argument("--repetitions", type=int, default=10)
    arguments = parser.parse_args()
    result = profile(**vars(arguments))

    print(
        json.dumps(
            {
                name: {
                    "parameters": stages["combined-network"]["resources"]["parameters"],
                    "conv_linear_macs": stages["combined-network"]["resources"][
                        "conv_linear_macs"
                    ],
                    "desktop_runtime": stages["combined-network"]["desktop_runtime"],
                }
                for name, stages in result["variants"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
