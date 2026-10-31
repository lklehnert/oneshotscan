"""RGB-only document scanning with weight-free ink coding optimization."""

from dataclasses import asdict
import time

import numpy as np

from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
)
from oneshotscan.geometry.ink_coding import InkCodingConfig, optimize_ink_mesh
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class InkCodingScanner:
    def __init__(self, config=InkCodingConfig(), *, maximum_output_edge=4000):
        self.config = config
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {}
        self.receipt = {
            "architecture": "ink-coding",
            "input": "ordinary unmarked RGB photograph only",
            "uses_learned_weights": False,
            "configuration": asdict(config),
            "maximum_output_edge": maximum_output_edge,
        }

    def scan(self, photo):
        started = time.perf_counter()
        source = as_float_image(photo, copy=False)
        outline = detect_contrast_outline(source)
        base = complete_page_source_mesh(outline, grid_hw=(65, 49))
        points, diagnostics = optimize_ink_mesh(source, base, self.config)
        row_lengths = np.linalg.norm(np.diff(base, axis=1), axis=-1).sum(axis=1)
        column_lengths = np.linalg.norm(np.diff(base, axis=0), axis=-1).sum(axis=0)
        ratio = float(
            np.median(row_lengths) / max(float(np.median(column_lengths)), 1e-8)
        )
        diagnostics.update(
            geometry_backend="ink-coding",
            outline=outline.diagnostics,
            aspect_estimator="projected contour arclength ratio; foreshortening is unresolved",
            timing_ms={"geometry_total": (time.perf_counter() - started) * 1000},
        )
        return render_geometry_prediction(
            source,
            points,
            ratio,
            diagnostics=diagnostics,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
