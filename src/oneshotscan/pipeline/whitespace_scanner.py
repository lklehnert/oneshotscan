"""A complete weight-free scanner driven by ordered whitespace corridors."""

from time import perf_counter

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.whitespace_paths import (
    coons_sample,
    contrast_page,
    detect_corridors,
    scanline_geometry,
)
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class WhitespaceGeometryScanner:
    def __init__(self, *, analysis_edge=640, use_paths=True, maximum_output_edge=4000):
        if type(analysis_edge) is not int or not 128 <= analysis_edge <= 1600:
            raise ValueError(
                "The corridor analysis edge must be an integer in 128..1600"
            )

        if type(use_paths) is not bool:
            raise ValueError("Corridor use must be an explicit boolean")

        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("The output edge limit must be an integer >= 128")

        self.analysis_edge = analysis_edge
        self.use_paths = use_paths
        self.maximum_output_edge = maximum_output_edge
        self.receipt = {
            "method": (
                "heuristic-whitespace" if use_paths else "whitespace-boundary-control"
            ),
            "learned_parameters": 0,
            "training_captures": 0,
            "checkpoint_sha256": None,
            "uses_learned_weights": False,
            "analysis_edge": analysis_edge,
            "use_paths": use_paths,
            "geometry": "ordered image-space paths and source arc-length interpolation",
        }
        self.model_hashes = {}

    def scan(self, photo):
        started = perf_counter()
        source = as_float_image(photo, copy=False)
        boundary = contrast_page(source)
        top_length = np.linalg.norm(np.diff(boundary.top, axis=0), axis=-1).sum()
        side_length = np.linalg.norm(np.diff(boundary.left, axis=0), axis=-1).sum()
        initial_ratio = float(top_length / side_length)

        if not 0.1 <= initial_ratio <= 10:
            raise ValueError(
                "The contrast boundary has an ill-conditioned aspect estimate"
            )

        height = self.analysis_edge
        width = max(128, round(height * initial_ratio))

        if width > self.analysis_edge:
            height = max(128, round(self.analysis_edge / initial_ratio))
            width = self.analysis_edge

        v, u = np.meshgrid(
            np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
        )
        analysis_grid = coons_sample(boundary, np.stack((u, v), axis=-1))
        chart = cv2.remap(
            source,
            analysis_grid[..., 0].astype(np.float32),
            analysis_grid[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
        )
        detected = perf_counter()
        records = []
        paths = ()
        quarter_turn = False

        if self.use_paths:
            horizontal, horizontal_records, _ = detect_corridors(chart)
            vertical, vertical_records, _ = detect_corridors(np.rot90(chart).copy())
            horizontal_score = sum(
                record["score"] for record in horizontal_records if record["selected"]
            )
            vertical_score = sum(
                record["score"] for record in vertical_records if record["selected"]
            )
            quarter_turn = vertical_score > horizontal_score * 1.2 and len(vertical) > 0

            if quarter_turn:
                boundary = boundary.quarter_turn()
                height, width = width, height
                paths, records = vertical, vertical_records
            else:
                paths, records = horizontal, horizontal_records

        grid, ratio, cues, levels = scanline_geometry(boundary, paths, (height, width))
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        origin = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, origin).copy()

        if origin % 2:
            ratio = 1 / ratio

        solved = perf_counter()
        diagnostics = {
            "method": self.receipt["method"],
            "input_contract": ["ordinary unmarked RGB photograph"],
            "uses_learned_weights": False,
            "uses_supplied_geometry": False,
            "uses_supplied_camera_intrinsics": False,
            "uses_supplied_page_dimensions": False,
            "corridor_count": len(paths),
            "corridor_candidates": records,
            "analysis_quarter_turn": quarter_turn,
            "output_corner_rotation": origin,
            "source_cue_xy": cues.tolist(),
            "spacing_estimator": "median source-distance gaps; perspective bias remains",
            "aspect_estimator": "source arc lengths divided by median-gap extent",
            "no_corridor_mode": "complete boundary-only reconstruction",
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            predicted_mask=boundary.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        finished = perf_counter()
        result["geometry_parameters"] = {
            "corridor_source_xy": cues,
            "corridor_levels": levels,
            "boundary_top": boundary.top,
            "boundary_right": boundary.right,
            "boundary_bottom": boundary.bottom,
            "boundary_left": boundary.left,
        }
        result["diagnostics"]["timing_ms"] = {
            "boundary_and_chart": (detected - started) * 1000,
            "corridor_geometry": (solved - detected) * 1000,
            "geometry_total": (solved - started) * 1000,
            "render_illumination": (finished - solved) * 1000,
            "total": (finished - started) * 1000,
        }
        return result
