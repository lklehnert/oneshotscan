"""Ordinary-photo scanning by an RGB-inferred 3D sheet and camera."""

import argparse
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.geometry.camera_sheet_model import (
    CAMERA_SHEET_SCHEMA,
    CameraSheetConfig,
    CameraSheetNet,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def checkpoint_digest(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


class CameraSheetScanner:
    def __init__(self, checkpoint_path, *, device="cpu", maximum_output_edge=4000):
        checkpoint_path = Path(checkpoint_path)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        if state.get("schema") != CAMERA_SHEET_SCHEMA:
            raise ValueError("A camera-coupled 3D sheet checkpoint is required")

        self.device = torch.device(device)
        self.model = CameraSheetNet(CameraSheetConfig(**state["config"]))
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(self.device).eval()
        self.image_edge = self.model.config.image_edge
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"camera_sheet": checkpoint_digest(checkpoint_path)}
        self.receipt = {
            "architecture": "RGB-inferred 3D material sheet and central camera",
            "model_configuration": self.model.configuration(),
            "checkpoint_step": state["step"],
            "image_edge": self.image_edge,
            "camera": "3x4 central camera inferred from RGB; no supplied calibration",
            "mapping": "projection of the complete inferred 3D material grid",
            "boundary": "perimeter of the RGB-inferred projected material grid",
            "aspect": "ratio of mean inferred 3D material arc lengths",
            "uses_learned_weights": True,
            "initialization": state["identity"]["initialization"],
            "device": str(self.device),
            "maximum_output_edge": maximum_output_edge,
            "source_pixels": "classical bilinear resampling of the input photograph",
        }

    @torch.inference_mode()
    def scan(self, photo):
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[-1] != 3:
            raise ValueError("Scanner inference requires an ordinary RGB photograph")

        started = time.monotonic()
        analysis = cv2.resize(
            source, (self.image_edge, self.image_edge), interpolation=cv2.INTER_AREA
        )
        tensor = torch.from_numpy(analysis).permute(2, 0, 1)[None].to(self.device)
        prediction = self.model(tensor)

        if not all(torch.isfinite(value).all() for value in prediction.values()):
            raise ValueError("The inferred sheet or camera contains nonfinite values")

        depth = prediction["depth"][0].cpu().numpy()

        if (depth <= 0.05).any():
            raise ValueError(
                "The inferred camera places sheet nodes behind its depth limit"
            )

        normalized = prediction["grid"][0].permute(1, 2, 0).cpu().numpy()
        sheet = prediction["sheet"][0].permute(1, 2, 0).cpu().numpy()
        camera = prediction["camera"][0].cpu().numpy()
        log_aspect = float(prediction["log_aspect"][0].cpu())

        if abs(log_aspect) > np.log(20):
            raise ValueError(
                "The inferred material proportion lies outside supported bounds"
            )

        grid = (normalized + 1) * np.asarray(source.shape[1::-1]) / 2 - 0.5
        ratio = float(np.exp(log_aspect))
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        orientation = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, orientation).copy()
        sheet = np.rot90(sheet, orientation).copy()
        depth = np.rot90(depth, orientation).copy()

        if orientation % 2:
            ratio = 1 / ratio

        diagnostics = {
            "architecture": self.receipt["architecture"],
            "uses_learned_weights": True,
            "orientation_quarter_turns": orientation,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "geometry_annotation_access": False,
            "supplied_camera_calibration": False,
            "camera_3x4": camera.tolist(),
            "minimum_inferred_depth": float(depth.min()),
            "maximum_inferred_depth": float(depth.max()),
            "sheet_z_range": [float(sheet[..., 2].min()), float(sheet[..., 2].max())],
            "timing_ms": {"geometry_total": (time.monotonic() - started) * 1000},
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {
            "inferred_sheet_xyz": sheet,
            "inferred_camera_3x4": camera,
            "inferred_camera_depth": depth,
        }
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
    scanner = CameraSheetScanner(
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
