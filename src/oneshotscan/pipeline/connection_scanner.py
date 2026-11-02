"""RGB-only mapping-connection inference with classical source resampling."""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.joint_potential_data import stream_hash
from oneshotscan.geometry.connection_rgb import load_connection_rgb
from oneshotscan.geometry.mapping_connection import reconstruct_connection
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class ConnectionScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        self.device = torch.device(device)
        self.model = load_connection_rgb(checkpoint).to(self.device).eval()
        self.config = self.model.config
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"connection_rgb": stream_hash(checkpoint)}
        self.receipt = {
            "architecture": "RGB mapping connection with three predicted gauge anchors",
            "configuration": self.model.describe(),
            "checkpoint_sha256": self.model_hashes["connection_rgb"],
            "boundary": "perimeter of the complete RGB-inferred material map",
            "aspect": "RGB-predicted material width over height",
            "source_pixels": "classical bilinear resampling of the original RGB",
            "uses_learned_weights": True,
            "device": str(self.device),
            "maximum_output_edge": maximum_output_edge,
        }

    @torch.inference_mode()
    def scan(self, photo):
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[-1] != 3:
            raise ValueError("Connection inference requires an ordinary RGB photograph")

        started = time.monotonic()
        overview = cv2.resize(
            source,
            (self.config.input_edge, self.config.input_edge),
            interpolation=cv2.INTER_AREA,
        )
        image = torch.from_numpy(overview).permute(2, 0, 1)[None].to(self.device)
        predictions = self.model(image)

        if not all(torch.isfinite(value).all() for value in predictions):
            raise ValueError("The RGB geometry prediction is nonfinite")

        encoded, anchors, log_aspect = [value[0].cpu().numpy() for value in predictions]
        parameters = {"predicted_gauge_anchors": anchors}
        diagnostics = {
            "architecture": self.receipt["architecture"],
            "uses_learned_weights": True,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "geometry_annotation_access": False,
            "supplied_camera_calibration": False,
            "mode": self.config.mode,
        }

        if self.config.mode == "connection":
            try:
                with np.errstate(over="raise", invalid="raise"):
                    coefficients = self.config.coefficient_scale * np.sinh(
                        encoded.astype(float)
                    )
            except FloatingPointError as error:
                raise ValueError(
                    "Decoded RGB connection coefficients overflow"
                ) from error

            reconstructed = reconstruct_connection(coefficients, anchors)
            field = reconstructed.mapping
            diagnostics["integration_equation_residual_rms"] = (
                reconstructed.residual_rms
            )
            diagnostics["integration_anchor_error_max"] = reconstructed.anchor_error_max
            parameters["predicted_mapping_connection"] = coefficients
        else:
            field = encoded.astype(float)

        if abs(float(log_aspect)) > np.log(20):
            raise ValueError("The RGB-predicted page proportion is unsupported")

        source_extent = np.array(source.shape[1::-1], dtype=float) - 1
        grid = field * source_extent
        ratio = float(np.exp(log_aspect))
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        orientation = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, orientation).copy()

        if orientation % 2:
            ratio = 1 / ratio

        diagnostics["orientation_quarter_turns"] = orientation
        diagnostics["timing_ms"] = {
            "geometry_total": (time.monotonic() - started) * 1000
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = parameters
        result["diagnostics"]["timing_ms"]["geometry_total"] = (
            time.monotonic() - started
        ) * 1000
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
    scanner = ConnectionScanner(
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
