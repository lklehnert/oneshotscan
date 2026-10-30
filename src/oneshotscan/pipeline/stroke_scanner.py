"""A weight-free full-page scanner driven by opposite-edge stroke widths."""

from time import perf_counter

import cv2
import numpy as np

from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.stroke_metric import StrokeRays, detect_stroke_rays
from oneshotscan.geometry.stroke_rectification import (
    contrast_page_mesh,
    fit_stroke_chart,
    inverse_separable_mesh,
)
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class StrokeGeometryScanner:
    def __init__(
        self, *, analysis_edge=640, use_strokes=True, maximum_output_edge=4000
    ):
        if (
            type(analysis_edge) is not int
            or analysis_edge < 128
            or type(use_strokes) is not bool
            or type(maximum_output_edge) is not int
            or maximum_output_edge < 128
        ):
            raise ValueError("Invalid stroke-scanner configuration")

        self.analysis_edge = analysis_edge
        self.use_strokes = use_strokes
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {}
        self.receipt = {
            "method": "opposite-edge-width-separable-chart-v1",
            "use_strokes": use_strokes,
            "analysis_edge": analysis_edge,
            "maximum_output_edge": maximum_output_edge,
            "learned_parameters": 0,
            "uses_learned_weights": False,
            "fallback": "explicitly recorded contrast-boundary-only attempt",
            "geometric_assumption": (
                "dominant constant intrinsic stroke width and separable chart distortion"
            ),
        }

    def scan(self, photo):
        started = perf_counter()
        image = as_float_image(photo, copy=False)
        mesh, mask, ratio = contrast_page_mesh(image)
        outlined = perf_counter()
        identity_axis = np.linspace(0, 1, 9)
        horizontal = identity_axis.copy()
        vertical = identity_axis.copy()
        rays = StrokeRays(np.empty((0, 2)), np.empty((0, 2)), np.empty(0), {})
        diagnostics = {
            "method": self.receipt["method"],
            "uses_learned_weights": False,
            "geometry_evidence": "contrast-boundary-only control",
            "source_cue_xy": [],
            "assumptions": self.receipt["geometric_assumption"],
            "unobserved_regions": "filled by the separable-chart prior, without a crop",
        }

        if self.use_strokes:
            scale = min(1.0, self.analysis_edge / max(image.shape[:2]))
            analysis_hw = tuple(max(2, round(size * scale)) for size in image.shape[:2])
            analysis = cv2.resize(
                image, analysis_hw[::-1], interpolation=cv2.INTER_AREA
            )
            measured = detect_stroke_rays(analysis)
            source_scale = np.array(image.shape[1::-1]) / np.array(analysis_hw[::-1])
            rays = StrokeRays(
                (measured.start_xy + 0.5) * source_scale - 0.5,
                (measured.end_xy + 0.5) * source_scale - 0.5,
                measured.confidence,
                measured.diagnostics,
            )
            diagnostics["stroke_observations"] = rays.diagnostics

            try:
                horizontal, vertical, ratio, fitted = fit_stroke_chart(
                    mesh, rays, ratio
                )
            except ValueError as error:
                diagnostics["fallback_reason"] = str(error)
                diagnostics["geometry_evidence"] = "contrast-boundary-only fallback"
            else:
                diagnostics.update(fitted)
                diagnostics["geometry_evidence"] = "opposite-edge-width fit"

        fitted_at = perf_counter()
        grid = inverse_separable_mesh(mesh, horizontal, vertical)
        diagnostics["timing_ms"] = {
            "outline": (outlined - started) * 1000,
            "stroke_fit": (fitted_at - outlined) * 1000,
            "geometry_total": (perf_counter() - started) * 1000,
        }
        result = render_geometry_prediction(
            image,
            grid,
            ratio,
            diagnostics=diagnostics,
            predicted_mask=mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {
            "initial_boundary_mesh": mesh,
            "horizontal_chart_knots": horizontal,
            "vertical_chart_knots": vertical,
            "stroke_ray_start_source_xy": rays.start_xy,
            "stroke_ray_end_source_xy": rays.end_xy,
            "stroke_ray_confidence": rays.confidence,
        }
        return result
