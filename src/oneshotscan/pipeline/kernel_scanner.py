"""Complete source-pixel scanning with the learned non-neural RGB kernel."""

from pathlib import Path
import time

import numpy as np

from oneshotscan.geometry.kernel_operator import RGBKernelOperator, file_hash
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class RGBKernelScanner:
    def __init__(self, checkpoint, *, maximum_output_edge=4000):
        self.model = RGBKernelOperator.load(checkpoint)
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {
            "kernel": file_hash(checkpoint),
            "configuration": file_hash(Path(checkpoint).with_suffix(".json")),
        }
        self.receipt = {
            "method": "rgb-kernel-shape-operator",
            "uses_learned_weights": True,
            "uses_neural_features": False,
            "training_centers": len(self.model.centers),
            "bandwidth_squared": self.model.bandwidth_squared,
            "ridge": self.model.config.ridge,
            "grid_hw": list(self.model.config.grid_hw),
            "maximum_output_edge": maximum_output_edge,
        }

    def scan(self, photo):
        started = time.monotonic()
        photo = as_float_image(photo, copy=False)
        unit, log_aspect = self.model.predict(photo)
        grid = unit * np.asarray(photo.shape[1::-1]) - 0.5
        ratio = float(np.exp(log_aspect))
        diagnostics = {
            "backend": "rgb-kernel-shape-operator",
            "uses_learned_weights": True,
            "uses_neural_features": False,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "geometry_annotations_at_inference": False,
            "boundary_or_fitting_postprocessing": False,
            "timing_ms": {"geometry_total": (time.monotonic() - started) * 1000},
        }
        return render_geometry_prediction(
            photo,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
