"""Ordinary-RGB scanning with a learned global Fourier operator."""

from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.geometry.fourier_operator import load_fourier_geometry
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class FourierGeometryScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=6000):
        checkpoint = Path(checkpoint)
        self.model, self.provenance = load_fourier_geometry(checkpoint, device)
        self.device = torch.device(device)
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {
            "fourier_geometry": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        }
        self.receipt = {
            "architecture": "rgb-global-fourier-integral-operator",
            "input": "ordinary unmarked RGB photograph only",
            "configuration": asdict(self.model.config),
            "training_provenance": self.provenance,
            "device": str(self.device),
            "maximum_output_edge": maximum_output_edge,
            "boundary": "predicted complete material-grid perimeter",
            "geometry_resampling": "original RGB pixels",
            "learned_content_synthesis": False,
        }

    def scan(self, photo):
        started = time.perf_counter()
        source = as_float_image(photo, copy=False)
        edge = self.model.config.input_edge
        resized = cv2.resize(source, (edge, edge), interpolation=cv2.INTER_AREA)
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(resized, -1, 0)))
        image = image[None].to(self.device)

        with torch.no_grad():
            normalized_grid, log_aspect = self.model(image)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        normalized_grid = normalized_grid.movedim(1, -1).cpu().numpy()[0]
        native_grid = normalized_grid * np.asarray(source.shape[1::-1]) - 0.5
        ratio = float(np.exp(np.clip(float(log_aspect[0].cpu()), -5, 5)))
        diagnostics = {
            "geometry_backend": "rgb-global-fourier-integral-operator",
            "uses_learned_weights": True,
            "boundary_source": "predicted complete material-grid perimeter",
            "boundary_refitting_applied": False,
            "input_analysis_hw": [edge, edge],
            "image_observations": "all RGB analysis pixels; no sparse cue detector",
            "source_cue_xy": [],
            "timing_ms": {
                "geometry_total": (time.perf_counter() - started) * 1000
            },
        }
        return render_geometry_prediction(
            source,
            native_grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
