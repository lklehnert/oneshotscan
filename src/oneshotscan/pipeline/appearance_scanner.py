"""RGB-only inference for matched material-appearance training experiments."""

import math
from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.data.counterfactual_rgb import analysis_frame, inverse_frame_points
from oneshotscan.geometry.appearance_invariant_map import load_appearance_map
from oneshotscan.geometry.appearance_training import sha256
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class AppearanceInvariantScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        self.model, identity = load_appearance_map(checkpoint, device=device)
        self.device = device
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"appearance_map": sha256(checkpoint)}
        self.receipt = {
            "architecture": "shared fresh spatial-mixing RGB CNN",
            "training_arm": identity["arm"],
            "checkpoint": str(Path(checkpoint).resolve()),
            "training_identity": identity,
            "inference_input": "ordinary unmarked RGB photograph only",
            "camera_intrinsics_supplied": False,
            "manual_page_dimensions_supplied": False,
            "boundary_model_used": False,
            "frozen_coarse_map_used": False,
            "final_boundary_refit": False,
            "resampling": "classical bilinear resampling of original source pixels",
            "source_frame": "letterbox from RGB dimensions with exact affine inverse",
        }

    def scan(self, photo):
        started = time.perf_counter()
        photo = as_float_image(photo, copy=False)
        analysis, affine = analysis_frame(photo, self.model.config.input_edge)
        pixels = torch.from_numpy(analysis.transpose(2, 0, 1).copy())[None]
        pixels = pixels.to(self.device)

        with torch.no_grad():
            grid, log_aspect = self.model(pixels)

        points = grid[0].permute(1, 2, 0).cpu().numpy()
        points = points * self.model.config.input_edge - 0.5
        points = inverse_frame_points(points, affine)
        ratio = math.exp(float(log_aspect[0].cpu()))
        diagnostics = {
            "method": self.receipt,
            "timing_ms": {"geometry": (time.perf_counter() - started) * 1000},
            "raw_grid_hw": list(points.shape[:2]),
            "uses_learned_weights": True,
        }
        result = render_geometry_prediction(
            photo,
            points,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["diagnostics"]["timing_ms"]["geometry_total"] = (
            time.perf_counter() - started
        ) * 1000
        return result
