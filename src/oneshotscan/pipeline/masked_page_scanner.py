"""Original-pixel scan rendering from a masked-page geometry checkpoint."""

import math
from pathlib import Path
import time

import torch

from oneshotscan.data.counterfactual_rgb import analysis_frame, inverse_frame_points
from oneshotscan.geometry.appearance_training import sha256
from oneshotscan.geometry.masked_page import load_masked_page_geometry
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class MaskedPageScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        self.model, identity = load_masked_page_geometry(checkpoint, device=device)
        self.device = device
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"masked_page_geometry": sha256(checkpoint)}
        self.receipt = {
            "architecture": "photographic transformer with material cross-attention",
            "training_identity": identity,
            "checkpoint": str(Path(checkpoint).resolve()),
            "inference_input": "ordinary unmarked RGB photograph only",
            "learned_rgb_output": False,
            "pretraining_reconstruction_decoder_used_at_inference": False,
            "frozen_coarse_map_used": False,
            "boundary_model_used": False,
            "final_boundary_refit": False,
            "camera_intrinsics_supplied": False,
            "manual_page_dimensions_supplied": False,
            "resampling": "bilinear resampling of original source pixels",
        }

    def scan(self, photo):
        started = time.perf_counter()
        photo = as_float_image(photo, copy=False)
        edge = self.model.config.input_edge
        analysis, affine = analysis_frame(photo, edge)
        image = torch.from_numpy(analysis.transpose(2, 0, 1).copy())[None]

        with torch.no_grad():
            chart, log_aspect = self.model(image.to(self.device))

        points = chart[0].permute(1, 2, 0).cpu().numpy() * edge - 0.5
        points = inverse_frame_points(points, affine)
        ratio = math.exp(float(log_aspect[0].cpu()))
        diagnostics = {
            "method": self.receipt,
            "uses_learned_weights": True,
            "raw_grid_hw": list(points.shape[:2]),
            "timing_ms": {"geometry": (time.perf_counter() - started) * 1000},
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
