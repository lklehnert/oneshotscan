"""Inspect guard decisions behind a failed float correction-graph comparison."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from export_photo_models import lighting_stages
from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.deployment.runtime import StageInputs, export_stage
from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets


class GuardOutputs(nn.Module):
    """Expose existing intermediate tensors without changing their computation."""

    def __init__(self, correction):
        super().__init__()
        self.correction = correction
        self.observed = {}
        self.handles = [
            correction.paper.background.register_forward_hook(self.capture_base),
            correction.paper.head.register_forward_hook(self.capture_logits),
        ]

    def capture_base(self, module, inputs, output):
        self.observed["base"] = output

    def capture_logits(self, module, inputs, output):
        self.observed["logits"] = output

    def forward(self, image, prior, support, geometry, coefficients):
        field = self.correction(image, prior, support, geometry, coefficients)
        base, logits = self.observed["base"], self.observed["logits"]
        reflectance = image / base.clamp_min(self.correction.config.minimum_field)
        spread = reflectance.amax(dim=1, keepdim=True) - reflectance.amin(
            dim=1, keepdim=True
        )
        minimum = reflectance.amin(dim=1, keepdim=True)
        probability = torch.sigmoid(logits)
        selected = (
            (probability >= self.correction.config.paper_threshold)
            & (spread < 0.15)
            & (minimum > self.correction.config.minimum_reflectance_ratio)
        )
        return field, base, logits, selected, spread, minimum

    def close(self):
        for handle in self.handles:
            handle.remove()


def diagnose(image_path, intrinsics_path, original_export, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Export diagnosis needs a fresh output directory")

    assets = replace(
        ScanModelAssets(),
        grid=Path("artifacts/oneshotscan-compact-grid-detail-8000/best.pt"),
    )
    scanner = PhotoScanner(assets, device="cpu")
    photo = read_rgb(image_path)
    camera = np.asarray(json.loads(intrinsics_path.read_text()), dtype=float)
    result = scanner.scan(photo, camera)
    stages, _ = lighting_stages(scanner, result, (1200, 848))
    stage = stages[1]
    wrapper = GuardOutputs(stage.model).eval()
    names = ("field", "base", "logits", "selected", "spread", "minimum")
    diagnostic = StageInputs(
        "correction-guard-diagnostic", wrapper, stage.inputs, stage.input_names, names
    )
    output.mkdir(parents=True)

    try:
        exported = export_stage(diagnostic, output / "guard-diagnostic.onnx")

        with torch.inference_mode():
            expected = [value.numpy() for value in wrapper(*stage.inputs)]
    finally:
        wrapper.close()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(output / "guard-diagnostic.onnx"), sess_options=options
    )
    feed = {
        name: value.numpy()
        for name, value in zip(stage.input_names, stage.inputs, strict=True)
    }
    actual = session.run(list(names), feed)
    original = ort.InferenceSession(str(original_export), sess_options=options).run(
        ["field"], feed
    )[0]
    unoptimized_options = ort.SessionOptions()
    unoptimized_options.intra_op_num_threads = 2
    unoptimized_options.inter_op_num_threads = 1
    unoptimized_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    unoptimized = ort.InferenceSession(
        str(original_export), sess_options=unoptimized_options
    ).run(["field"], feed)[0]
    original_error = np.max(np.abs(original - expected[0]), axis=1)[0]
    original_worst = np.argwhere(original_error > 2e-4)
    original_samples = []

    for row, column in original_worst:
        original_samples.append(
            {
                "row": int(row),
                "column": int(column),
                "field_max_error": float(original_error[row, column]),
                "selected_pytorch": bool(expected[3][0, 0, row, column]),
                "selected_diagnostic_ort": bool(actual[3][0, 0, row, column]),
                "logits_pytorch": float(expected[2][0, 0, row, column]),
                "reflectance_spread_pytorch": float(expected[4][0, 0, row, column]),
                "minimum_reflectance_pytorch": float(expected[5][0, 0, row, column]),
                "image_rgb": stage.inputs[0][0, :, row, column].tolist(),
                "base_rgb": expected[1][0, :, row, column].tolist(),
            }
        )

    field_error = np.max(np.abs(actual[0] - expected[0]), axis=1)[0]
    changed = actual[3][0, 0] != expected[3][0, 0]
    photo_tensor = stage.inputs[0].numpy()
    corrected = []

    for field in (expected[0], actual[0]):
        gain = np.minimum(stage.model.config.paper_white / field, 8)
        corrected.append(np.clip(photo_tensor * gain, 0, 1))

    pixel_error = np.max(np.abs(corrected[0] - corrected[1]), axis=1)[0]
    uint8_error = np.max(
        np.abs(
            np.rint(corrected[0] * 255).astype(np.int16)
            - np.rint(corrected[1] * 255).astype(np.int16)
        ),
        axis=1,
    )[0]
    worst = np.dstack(
        np.unravel_index(np.argsort(field_error.ravel())[-16:], field_error.shape)
    )[0]
    samples = []

    for row, column in worst:
        sample = {
            "row": int(row),
            "column": int(column),
            "field_max_error": float(field_error[row, column]),
            "corrected_rgb_max_error": float(pixel_error[row, column]),
            "guard_changed": bool(changed[row, column]),
        }

        for name, first, second in zip(
            names[2:], expected[2:], actual[2:], strict=True
        ):
            sample[name] = {
                "pytorch": first[0, 0, row, column].item(),
                "onnxruntime": second[0, 0, row, column].item(),
            }

        samples.append(sample)

    report = {
        "scope": "diagnosis of the existing portrait export; unchanged model and parity limits",
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "intrinsics_sha256": hashlib.sha256(intrinsics_path.read_bytes()).hexdigest(),
        "model_sha256": {**scanner.geometry.hashes, **scanner.lighting.hashes},
        "original_export_sha256": hashlib.sha256(
            original_export.read_bytes()
        ).hexdigest(),
        "original_and_diagnostic_ort_field_max_difference": float(
            np.max(np.abs(original - actual[0]))
        ),
        "original_default_ort_field_max_error": float(original_error.max()),
        "original_unoptimized_ort_field_max_error": float(
            np.max(np.abs(unoptimized - expected[0]))
        ),
        "original_default_ort_outliers": original_samples,
        "optimization_disabled_is_deployment_qualification": False,
        "guard_decision_changes": int(changed.sum()),
        "field_error_above_original_atol_pixels": int((field_error > 2e-4).sum()),
        "field_error_above_original_atol_without_guard_change": int(
            ((field_error > 2e-4) & ~changed).sum()
        ),
        "corrected_rgb_max_difference": float(pixel_error.max()),
        "corrected_uint8_max_difference": int(uint8_error.max()),
        "corrected_uint8_changed_pixels": int((uint8_error > 0).sum()),
        "intermediate_export": exported,
        "largest_field_errors": samples,
    }
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("--original-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = vars(parser.parse_args())
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = diagnose(
        arguments["image"],
        arguments["intrinsics"],
        arguments["original_export"],
        arguments["output"],
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
