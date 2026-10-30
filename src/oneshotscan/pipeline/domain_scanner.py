"""Weight-free scanning through image-domain harmonic uniformization."""

from time import perf_counter

import numpy as np

from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
)
from oneshotscan.geometry.domain_uniformization import (
    backward_domain_grid,
    grid_triangles,
    solve_domain_chart,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class DomainGeometryScanner:
    def __init__(self, *, mesh_hw=(89, 61), maximum_output_edge=4000):
        grid_triangles(mesh_hw)

        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("The output edge limit must be an integer >= 128")

        self.mesh_hw = tuple(mesh_hw)
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {}
        self.receipt = {
            "method": "heuristic-image-domain-uniformization",
            "learned_parameters": 0,
            "training_captures": 0,
            "checkpoint_sha256": None,
            "uses_learned_weights": False,
            "mesh_hw": list(mesh_hw),
            "geometry": "2D source-domain mixed-boundary harmonic coordinates",
            "aspect_estimator": "image-domain conformal modulus",
            "physical_assumption": "source-plane metric approximates the page metric",
        }

    def scan(self, photo):
        started = perf_counter()
        source = as_float_image(photo, copy=False)
        outline = detect_contrast_outline(source)
        detected = perf_counter()
        source_mesh = complete_page_source_mesh(outline, self.mesh_hw)
        chart = solve_domain_chart(source_mesh)
        grid = backward_domain_grid(chart, self.mesh_hw)
        ratio = chart.width_over_height
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        origin = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, origin).copy()

        if origin % 2:
            ratio = 1 / ratio

        solved = perf_counter()
        diagnostics = {
            **chart.diagnostics,
            "method": self.receipt["method"],
            "input_contract": ["ordinary unmarked RGB photograph"],
            "uses_learned_weights": False,
            "uses_supplied_geometry": False,
            "uses_supplied_camera_intrinsics": False,
            "uses_supplied_page_dimensions": False,
            "output_corner_rotation": origin,
            "boundary": outline.diagnostics,
            "source_cue_xy": [],
            "internal_content_used": False,
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        finished = perf_counter()
        result["geometry_parameters"] = {
            "source_mesh_xy": source_mesh,
            "harmonic_source_uv": chart.uv,
            "source_triangles": chart.triangles,
        }
        result["timing_ms"] = {
            "boundary": (detected - started) * 1000,
            "geometry_solve": (solved - detected) * 1000,
            "geometry_total": (solved - started) * 1000,
            "source_render_and_illumination": (finished - solved) * 1000,
            "total": (finished - started) * 1000,
        }
        result["diagnostics"]["timing_ms"] = result["timing_ms"]

        return result
