"""RGB-only inference for the paired full-corpus exact-C4 experiment."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.joint_potential_data import stream_hash
from oneshotscan.geometry.cyclic_equivariance import load_cyclic_model
from oneshotscan.geometry.cyclic_preprocessing import (
    NORMALIZATION,
    extent_to_native,
    prepare_images,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class CyclicScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        checkpoint = Path(checkpoint)
        summary_path = checkpoint.with_name("summary.json")
        summary = json.loads(summary_path.read_text())
        self.device = torch.device(device)
        self.model = load_cyclic_model(checkpoint).to(self.device).eval()
        self.config = self.model.config
        model_hash = stream_hash(checkpoint)
        identity = summary.get("identity", {})
        counts = summary.get("training_captures_by_source", {})

        if (
            summary.get("schema") != "oneshotscan-cyclic-corpus-v1"
            or summary.get("complete") is not True
            or summary.get("model_sha256") != model_hash
            or summary.get("normalization") != NORMALIZATION
            or identity.get("normalization") != NORMALIZATION
            or identity.get("configuration") != asdict(self.config)
            or identity.get("training_validation_capture_overlap") != 0
            or summary.get("completed_steps", 0) <= 0
            or summary["completed_steps"] != identity.get("steps")
            or set(counts) != {"doc3d", "uvdoc-raw"}
            or any(type(value) is not int or value <= 0 for value in counts.values())
            or summary.get("seen_training_ids_by_source") != counts
        ):
            raise ValueError(
                "A complete, matching pixel-extent corpus receipt is required"
            )

        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {
            "cyclic_page_map": model_hash,
            "corpus_receipt": stream_hash(summary_path),
        }
        self.receipt = {
            "architecture": (
                "exact-C4 image reasoning"
                if self.model.cyclic
                else "conventional C1 control"
            ),
            "configuration": self.model.describe(),
            "normalization": NORMALIZATION,
            "boundary": "perimeter of the RGB-predicted complete material map",
            "aspect": "RGB-predicted width over height",
            "orientation": "minimum-sum predicted corner, with aspect parity",
            "source_pixels": "bilinear sampling of the original RGB; multiplicative illumination gains",
            "input_contract": ["ordinary unmarked RGB photograph"],
            "uses_learned_weights": True,
            "device": str(self.device),
            "maximum_output_edge": maximum_output_edge,
        }

    @torch.inference_mode()
    def scan(self, photo):
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[-1] != 3:
            raise ValueError("Cyclic inference requires an ordinary RGB photograph")

        started = time.monotonic()
        pixels = torch.from_numpy(np.array(source, copy=True)).permute(2, 0, 1)[None]
        image = prepare_images(pixels.to(self.device), self.config.input_edge)
        mapping, log_aspect = self.model(image)

        if not torch.isfinite(mapping).all() or not torch.isfinite(log_aspect).all():
            raise ValueError("The RGB geometry prediction is nonfinite")

        field = mapping[0].cpu().numpy()
        predicted_log_aspect = float(log_aspect[0].cpu())

        if abs(predicted_log_aspect) > np.log(20):
            raise ValueError("The RGB-predicted page proportion is unsupported")

        grid = extent_to_native(field, source.shape[:2])
        ratio = float(np.exp(predicted_log_aspect))
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        turns = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, turns).copy()

        if turns % 2:
            ratio = 1 / ratio

        diagnostics = {
            "architecture": self.receipt["architecture"],
            "uses_learned_weights": True,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "geometry_annotation_access": False,
            "supplied_camera_calibration": False,
            "orientation_quarter_turns": turns,
            "normalization": NORMALIZATION,
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {"predicted_pixel_extent_field": field}
        result["diagnostics"]["timing_ms"] = {
            "geometry_total": (time.monotonic() - started) * 1000
        }
        return result

    def resource_snapshot(self):
        return {
            "device": str(self.device),
            "parameters": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "cuda_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0
            ),
        }


def main():
    from oneshotscan.evaluation.rgb_scanner import evaluate_rgb_scanner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maximum-output-edge", type=int, default=4000)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    scanner = CyclicScanner(
        arguments.checkpoint,
        device=arguments.device,
        maximum_output_edge=arguments.maximum_output_edge,
    )
    evaluate_rgb_scanner(
        scanner,
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
        resume=arguments.resume,
    )


if __name__ == "__main__":
    main()
