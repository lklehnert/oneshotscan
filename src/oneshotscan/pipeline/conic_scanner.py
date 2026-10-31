"""Ordinary-photo scanning using scored conic-isotropy observations."""

import argparse
from time import perf_counter

import cv2
import numpy as np

from oneshotscan.geometry.conic_isotropy import (
    chart_nodes,
    chart_samples,
    detect_concentric_rings,
    fit_conic_chart,
    invert_conic_chart,
)
from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class ConicGeometryScanner:
    def __init__(
        self,
        *,
        analysis_edge=1920,
        maximum_output_edge=4000,
        use_conic_constraints=True,
    ):
        if type(analysis_edge) is not int or not 256 <= analysis_edge <= 4096:
            raise ValueError("The conic analysis edge must be an integer in 256..4096")

        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("The output edge must be an integer >= 128")

        if type(use_conic_constraints) is not bool:
            raise ValueError("The conic-control switch must be boolean")

        self.analysis_edge = analysis_edge
        self.maximum_output_edge = maximum_output_edge
        self.use_conic_constraints = use_conic_constraints
        self.model_hashes = {}
        self.receipt = {
            "method": "naturally printed conic-isotropy geometry",
            "uses_learned_weights": False,
            "learned_parameters": 0,
            "training_captures": 0,
            "analysis_edge": analysis_edge,
            "conic_constraints_enabled": use_conic_constraints,
            "chart_hw": [13, 11],
            "output_grid_hw": [89, 61],
            "cue_hypothesis": "selected concentric ellipses were circular rings on the page",
            "hypothesis_limit": "ellipses and letter outlines may violate circularity",
            "boundary": "RGB contrast contour retaining all four curved sides",
            "aspect": "joint conic isotropy fit, initialized by source-side arc lengths",
            "source_rendering": "bilinear original-photo resampling",
        }

    def scan(self, photo):
        started = perf_counter()
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[-1] != 3:
            raise ValueError("Scanner inference requires an ordinary RGB photograph")

        outline = detect_contrast_outline(source)
        basis = complete_page_source_mesh(outline, (129, 97))
        across = np.linalg.norm(np.diff(basis, axis=1), axis=-1).sum(1).mean()
        down = np.linalg.norm(np.diff(basis, axis=0), axis=-1).sum(0).mean()
        initial_aspect = float(across / max(down, 1e-8))

        if not 0.05 <= initial_aspect <= 20:
            raise ValueError("The detected page aspect lies outside supported bounds")

        height = max(64, round(self.analysis_edge / max(initial_aspect, 1)))
        width = max(64, round(height * initial_aspect))
        analysis_hw = (height, width)
        analysis_uv = chart_nodes(analysis_hw).reshape(-1, 2)
        addresses, _, _ = chart_samples(basis, analysis_uv)
        addresses = addresses.reshape(height, width, 2).astype(np.float32)
        analysis = cv2.remap(
            source,
            addresses[..., 0],
            addresses[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        support = cv2.remap(
            outline.mask.astype(np.uint8),
            addresses[..., 0],
            addresses[..., 1],
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        ).astype(bool)
        prepared = perf_counter()
        observations = (
            detect_concentric_rings(analysis, support)
            if self.use_conic_constraints
            else []
        )
        field, aspect, fit = fit_conic_chart(observations, analysis_hw, initial_aspect)
        inverse = invert_conic_chart(field)
        grid, _, _ = chart_samples(basis, inverse.reshape(-1, 2))
        grid = grid.reshape(*inverse.shape[:2], 2)
        centers = np.array([item.center_xy for item in observations]).reshape(-1, 2)
        cue_uv = centers / np.array([width - 1, height - 1])
        cues, _, _ = chart_samples(basis, cue_uv)
        solved = perf_counter()
        diagnostics = {
            "method": self.receipt["method"],
            "uses_learned_weights": False,
            "geometry_annotation_access": False,
            "supplied_camera_calibration": False,
            "supplied_page_dimensions": False,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "boundary": outline.diagnostics,
            "analysis_hw": list(analysis_hw),
            "conic_fit": fit,
            "source_cue_xy": cues.tolist(),
            "timing_ms": {
                "boundary_and_analysis": (prepared - started) * 1000,
                "conic_fit": (solved - prepared) * 1000,
                "geometry_total": (solved - started) * 1000,
            },
        }
        result = render_geometry_prediction(
            source,
            grid,
            aspect,
            diagnostics=diagnostics,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {
            "initial_source_mesh_xy": basis,
            "conic_forward_chart": field,
            "conic_inverse_chart": inverse,
            "conic_observation_chart_xy": centers,
            "conic_observation_covariances": np.array(
                [item.covariance for item in observations]
            ).reshape(-1, 2, 2),
            "conic_observation_scores": np.array([item.score for item in observations]),
            "conic_observation_shape_disagreement": np.array(
                [item.shape_disagreement for item in observations]
            ),
        }
        result["diagnostics"]["timing_ms"]["total"] = (perf_counter() - started) * 1000
        return result


def main():
    from oneshotscan.evaluation.rgb_scanner import evaluate_rgb_scanner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--analysis-edge", type=int, default=1920)
    parser.add_argument("--maximum-output-edge", type=int, default=4000)
    parser.add_argument("--boundary-control", action="store_true")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    scanner = ConicGeometryScanner(
        analysis_edge=arguments.analysis_edge,
        maximum_output_edge=arguments.maximum_output_edge,
        use_conic_constraints=not arguments.boundary_control,
    )
    evaluate_rgb_scanner(
        scanner,
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
        resume=arguments.resume,
    )


if __name__ == "__main__":
    main()
