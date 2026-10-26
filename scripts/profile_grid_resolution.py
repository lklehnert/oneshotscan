"""Profile the selected and control grids on the same predicted RGB page."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.boundary.model import load_boundary_checkpoint, predict_boundary
from oneshotscan.geometry.compact_grid import load_compact_grid, prepare_page
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.deployment.runtime import (
    StageInputs,
    benchmark_stage,
    export_stage,
    model_resources,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def profile(image, boundary, compact, larger, output, *, device="cpu", repetitions=10):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Grid profiles require a fresh output directory")

    if repetitions < 1 or device not in {"cpu", "cuda"}:
        raise ValueError("Profiling needs positive repetitions and CPU or CUDA")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA profiling requested but unavailable")

    photo = read_rgb(image)
    boundary_model, _ = load_boundary_checkpoint(boundary)
    predicted = predict_boundary(boundary_model, photo)
    checkpoints = {"selected256": compact, "control320": larger}
    stages = {}
    output.mkdir(parents=True)

    for name, checkpoint in checkpoints.items():
        model, metadata = load_compact_grid(checkpoint)
        prepared, _ = prepare_page(photo, predicted, input_size=model.config.input_size)
        tensor = torch.from_numpy(prepared.transpose(2, 0, 1).copy())[None]
        stage = StageInputs(
            name, model.eval(), (tensor,), ("page_rgb_mask",), ("xy", "relative_shape")
        )
        resources = model_resources(stage)
        exported = export_stage(stage, output / (name + ".onnx"))
        stage.model.to(device)
        stage.inputs = tuple(value.to(device) for value in stage.inputs)
        latency = benchmark_stage(stage, repetitions=repetitions)
        stages[name] = {
            "checkpoint_sha256": sha256(checkpoint),
            "training_manifest_sha256": metadata["manifest_sha256"],
            "config": model.config.to_dict(),
            "resources": resources,
            "export": exported,
            "desktop_latency": latency,
        }

    base = stages["selected256"]["resources"]
    control = stages["control320"]["resources"]
    report = {
        "schema": "oneshotscan-rgb-grid-resolution-profile-v1",
        "scope": "grid stage only, identical photograph and predicted RGB boundary",
        "image_sha256": sha256(image),
        "boundary_checkpoint_sha256": sha256(boundary),
        "source_sha256": {
            str(path): sha256(path)
            for path in (
                Path(__file__),
                Path("src/oneshotscan/geometry/compact_grid.py"),
                Path("src/oneshotscan/deployment/runtime.py"),
            )
        },
        "stages": stages,
        "control_over_selected": {
            "conv_linear_macs": control["conv_linear_macs"] / base["conv_linear_macs"],
            "largest_module_output_bytes": (
                control["largest_observed_module_output_tensor_bytes"]
                / base["largest_observed_module_output_tensor_bytes"]
            ),
        },
        "all_exports_float_parity": all(
            item["export"]["parity"]["result"] == "pass" for item in stages.values()
        ),
        "mobile_latency_measured": False,
        "phone_delegate_validated": False,
        "integer_quantization_validated": False,
        "production_selection_changed": False,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in ("image", "boundary", "compact", "larger", "output"):
        parser.add_argument("--" + name, type=Path, required=True)

    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repetitions", type=int, default=10)
    arguments = vars(parser.parse_args())
    torch.set_num_threads(2)
    cv2.setNumThreads(2)

    if arguments["device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)

    print(json.dumps(profile(**arguments), indent=2))


if __name__ == "__main__":
    main()
