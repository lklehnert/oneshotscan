"""Complete weight-free RGB-quadric/geodesic scanner and no-color control."""

import time

import numpy as np

from oneshotscan.geometry.chromatic_illumination import (
    select_paper_colors,
    srgb_to_linear,
)
from oneshotscan.geometry.chromatic_quadric import color_height_field, geodesic_chart
from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class ChromaticQuadricScanner:
    def __init__(self, *, use_color=True, maximum_output_edge=4000, grid_hw=(33, 25)):
        if type(use_color) is not bool:
            raise ValueError("The chromatic reconstruction mode must be explicit")

        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("A maximum scan edge of at least 128 pixels is required")

        if len(grid_hw) != 2 or any(
            type(size) is not int or not 3 <= size <= 65 for size in grid_hw
        ):
            raise ValueError(
                "The heuristic page grid needs two integer dimensions in 3..65"
            )

        self.use_color = use_color
        self.maximum_output_edge = maximum_output_edge
        self.grid_hw = grid_hw
        self.model_hashes = {}
        self.receipt = {
            "name": "chromatic-quadric" if use_color else "chromatic-quadric-no-color",
            "uses_learned_weights": False,
            "geometry_inputs": ["ordinary unmarked RGB photograph"],
            "grid_hw": list(grid_hw),
            "rgb_response_assumption": "standard sRGB inverse transfer; actual camera response unknown",
            "color_model": "spatially constant invertible RGB lighting applied to a uniform diffuse material",
            "gauge": "mean normal aligned to source Z; minimum-curl in-plane rotation",
            "camera": "orthographic height inference; no camera calibration supplied",
            "decoder": "opposing-side geodesic distance ratios on source-height mesh",
            "maximum_output_edge": maximum_output_edge,
        }

    def scan(self, photo):
        started = time.perf_counter()
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("One RGB photograph is required")

        outline = detect_contrast_outline(source)
        source_mesh = complete_page_source_mesh(outline, self.grid_hw)
        color_diagnostics = {"enabled": self.use_color}
        parameters = {"source_mesh_before_chart": source_mesh}
        locations = np.empty((0, 2))

        if self.use_color:
            locations, colors, selection = select_paper_colors(source)
            height, quadric, fitted = color_height_field(
                locations, srgb_to_linear(colors), source_mesh
            )
            color_diagnostics.update(selection=selection, calibration=fitted)
            parameters.update(color_quadric=quadric, selected_paper_source_xy=locations)
        else:
            height = np.zeros(self.grid_hw)

        grid, ratio, chart = geodesic_chart(source_mesh, height)
        parameters["source_height_mesh"] = height
        inference_seconds = time.perf_counter() - started
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
            diagnostics={
                "method": self.receipt["name"],
                "uses_learned_weights": False,
                "outline": outline.diagnostics,
                "color": color_diagnostics,
                "geodesic_chart": chart,
                "source_cue_xy": locations.tolist(),
                "boundary_input": "contrast contour detected from the supplied RGB",
                "geometry_input": "one ordinary unmarked RGB photograph",
                "timing_ms": {"inference": inference_seconds * 1000},
            },
        )
        result["diagnostics"]["timing_ms"]["geometry_total"] = (
            time.perf_counter() - started
        ) * 1000
        result["geometry_parameters"] = parameters
        return result
