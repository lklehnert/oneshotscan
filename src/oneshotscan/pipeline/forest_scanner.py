"""RGB-only scanning with a shape-indexed regression forest."""

import hashlib
from pathlib import Path
import time

import numpy as np

from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.shape_forest import ShapeIndexedForest, analysis_gray
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class ShapeForestScanner:
    def __init__(self, checkpoint, *, maximum_output_edge=4000):
        checkpoint = Path(checkpoint)
        self.model = ShapeIndexedForest.load(checkpoint)
        self.analysis_edge = self.model.provenance.get("analysis_edge")

        if (
            type(self.analysis_edge) is not int
            or self.analysis_edge < 32
            or len(self.model.trees) != self.model.config.stages
        ):
            raise ValueError(
                "A complete forest and its analysis resolution are required"
            )

        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {
            "forest": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        }
        self.receipt = {
            "architecture": "shape-indexed-regression-forest",
            "input": "ordinary unmarked RGB photograph only",
            "uses_learned_weights": True,
            "neural_network": False,
            "analysis_edge": self.analysis_edge,
            "configuration": self.model.config.__dict__,
            "training_provenance": self.model.provenance,
            "maximum_output_edge": maximum_output_edge,
        }

    def scan(self, photo):
        started = time.perf_counter()
        source = as_float_image(photo, copy=False)
        image = analysis_gray(source, self.analysis_edge)
        prediction = self.model.predict(image[None])[0]
        coordinates = prediction[:-1].reshape(*self.model.config.grid_hw, 2)
        grid = coordinates * np.asarray(source.shape[1::-1]) - 0.5
        ratio = float(np.exp(np.clip(prediction[-1], -10, 10)))
        diagnostics = {
            "geometry_backend": "shape-indexed-regression-forest",
            "uses_learned_weights": True,
            "neural_network": False,
            "forest_trees": len(self.model.trees),
            "boundary_source": "complete forest-predicted material-grid perimeter",
            "boundary_refitting_applied": False,
            "output_coordinates": "normalized source pixel centers times native WH minus 0.5",
            "source_cue_xy": grid[::4, ::4].reshape(-1, 2).tolist(),
            "timing_ms": {"geometry_total": (time.perf_counter() - started) * 1000},
        }
        return render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
