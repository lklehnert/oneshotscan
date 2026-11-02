"""Scan RGB photographs by retrieving and registering training-page content."""

import argparse
from pathlib import Path
import time

import numpy as np

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.content_retrieval import TrainingContentLibrary
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class ContentRetrievalScanner:
    def __init__(self, library, *, maximum_output_edge=4000):
        self.library = TrainingContentLibrary(library)
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {
            "content_library": file_hash(Path(library) / "library.json"),
            "fixed_features": self.library.report["features_sha256"],
        }
        self.receipt = {
            "architecture": "training-content retrieval and nonrigid registration",
            "uses_learned_weights": False,
            "input_contract": ["ordinary unmarked RGB photograph"],
            "library_training_captures": self.library.report["training_captures"],
            "validation_templates_indexed": 0,
            "requires_supplied_query_template": False,
            "boundary": "complete perimeter inferred through retrieved training content",
            "aspect": "training-content prior selected from RGB matches",
            "unknown_content_policy": "reject when correspondence gates fail",
            "source_pixels": "bilinear resampling of original RGB; multiplicative gains",
            "maximum_output_edge": maximum_output_edge,
        }

    def scan(self, photo):
        source = as_float_image(photo, copy=False)
        started = time.monotonic()
        registration = self.library.register(source)
        grid, ratio = registration.mapping, registration.aspect
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        turns = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, turns).copy()

        if turns % 2:
            ratio = 1 / ratio

        diagnostics = {
            "architecture": self.receipt["architecture"],
            "uses_learned_weights": False,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "geometry_annotation_access": False,
            "supplied_camera_calibration": False,
            "source_cue_xy": registration.inlier_source_xy.tolist(),
            "retrieved_training_id": registration.template_id,
            "material_match_hull_area": registration.material_hull_area,
            "homography_residual_source_px": registration.homography_residual_source_px,
            "orientation_quarter_turns": turns,
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {
            "content_match_source_xy": registration.inlier_source_xy,
            "content_match_material_uv": registration.inlier_material_uv,
        }
        result["diagnostics"]["timing_ms"] = {
            "geometry_total": (time.monotonic() - started) * 1000
        }
        return result


def main():
    from oneshotscan.evaluation.rgb_scanner import evaluate_rgb_scanner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native-rgb-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maximum-output-edge", type=int, default=4000)
    arguments = parser.parse_args()
    scanner = ContentRetrievalScanner(
        arguments.library, maximum_output_edge=arguments.maximum_output_edge
    )
    evaluate_rgb_scanner(
        scanner,
        arguments.manifest,
        arguments.native_rgb_root,
        arguments.output,
    )


if __name__ == "__main__":
    main()
