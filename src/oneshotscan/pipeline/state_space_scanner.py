"""Complete RGB-only scanning from a cross-raster state-space prediction."""

from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.evaluation.state_space_training import SCHEMA, digest
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.selective_scan import StateGeometry, StateGeometryConfig
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class StateSpaceScanner:
    def __init__(self, checkpoint_path, *, device="cpu", maximum_output_edge=4000):
        checkpoint_path = Path(checkpoint_path)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        if state.get("schema") != SCHEMA:
            raise ValueError(
                "An independently trained state-space checkpoint is required"
            )

        self.device = torch.device(device)
        self.model = StateGeometry(StateGeometryConfig(**state["config"]))
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(self.device).eval()
        self.image_edge = state["identity"]["training"]["image_edge"]
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"state_geometry": digest(checkpoint_path)}
        self.receipt = {
            "architecture": "four full-raster input-selective diagonal-state geometry",
            "model_configuration": self.model.configuration(),
            "image_edge": self.image_edge,
            "checkpoint_step": state["step"],
            "boundary": "perimeter of the complete RGB-predicted material grid",
            "aspect": "RGB-predicted page width over height",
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
        normalized = prediction["grid"][0].permute(1, 2, 0).cpu().numpy()
        log_aspect = float(prediction["log_aspect"][0].cpu())

        if not np.isfinite(log_aspect) or abs(log_aspect) > np.log(20):
            raise ValueError(
                "The predicted page proportion lies outside supported bounds"
            )

        grid = (normalized + 1) * np.asarray(source.shape[1::-1]) / 2 - 0.5
        ratio = float(np.exp(log_aspect))
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        orientation = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, orientation).copy()

        if orientation % 2:
            ratio = 1 / ratio

        diagnostics = {
            "architecture": self.receipt["architecture"],
            "uses_learned_weights": True,
            "orientation_quarter_turns": orientation,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "geometry_annotation_access": False,
            "timing_ms": {"geometry_total": (time.monotonic() - started) * 1000},
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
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
