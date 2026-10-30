"""A weight-free scanner using closed drawing borders and free line levels."""

from time import perf_counter

import numpy as np

from oneshotscan.geometry.rectilinear_incidence import (
    extract_incidence,
    invert_incidence,
    project_points,
    solve_incidence,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class IncidenceGeometryScanner:
    """Infer a complete page chart from RGB, without font or learned assets."""

    def __init__(self, *, device="cpu", maximum_output_edge=4000):
        if device != "cpu":
            raise ValueError("The incidence scanner executes classical CPU algorithms")

        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("The scan edge limit must be an integer >= 128")

        self.maximum_output_edge = maximum_output_edge
        self.receipt = {
            "method": "heuristic-incidence",
            "training_captures": 0,
            "learned_parameters": 0,
            "uses_learned_weights": False,
            "checkpoint_sha256": None,
            "uses_font_templates": False,
            "model": "closed drawing cycles, free line levels and a forward chart",
            "uniform_row_or_column_spacing_assumed": False,
        }
        self.model_hashes = {}

    def scan(self, photo):
        started = perf_counter()
        source = as_float_image(photo, copy=False)
        evidence = extract_incidence(source)
        detected = perf_counter()
        field, fitted = solve_incidence(
            evidence.boundary, evidence.traces, evidence.domain
        )
        points, inverse_residual = invert_incidence(field, evidence.domain)
        grid = project_points(np.linalg.inv(evidence.source_to_chart), points)
        solved = perf_counter()
        chart_points = (
            np.concatenate([trace.points for trace in evidence.traces])
            if evidence.traces
            else np.empty((0, 2))
        )
        source_cues = project_points(
            np.linalg.inv(evidence.source_to_chart), chart_points
        )
        diagnostics = {
            "method": "heuristic-incidence",
            "input_contract": ["ordinary unmarked RGB photograph"],
            "uses_learned_weights": False,
            "uses_supplied_geometry": False,
            "uses_supplied_camera_intrinsics": False,
            "uses_supplied_page_dimensions": False,
            "evidence": evidence.diagnostics,
            "chart_fit": fitted,
            "inverse_maximum_residual_paper_units": inverse_residual,
            "source_cue_xy": source_cues.tolist(),
        }
        result = render_geometry_prediction(
            source,
            grid,
            evidence.ratio,
            diagnostics=diagnostics,
            predicted_mask=evidence.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        finished = perf_counter()
        result["geometry_parameters"] = {
            "incidence_forward_field": field,
            "incidence_forward_domain": evidence.domain,
            "source_to_projective_chart": evidence.source_to_chart,
            "incidence_trace_source_xy": source_cues,
        }
        result["diagnostics"]["timing_ms"] = {
            "evidence": (detected - started) * 1000,
            "chart_fit": (solved - detected) * 1000,
            "geometry_total": (solved - started) * 1000,
            "render_illumination": (finished - solved) * 1000,
            "total": (finished - started) * 1000,
        }
        return result
