"""Weight-free scanning with an inferred camera and arc-length paper surface."""

import time

import numpy as np

from oneshotscan.geometry.contrast_outline import detect_contrast_outline
from oneshotscan.geometry.cylinder_surface import (
    CylinderEvidence,
    decode_parameters,
    fit_cylinder,
    project_surface,
    source_photo,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.structure_chains import extract_structure_chains
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def boundary_evidence(outline, chains, image_hw, *, points_per_side=40):
    contour = outline.contour_xy
    indices = outline.corner_indices
    stops = np.append(indices, len(contour) + indices[0])
    sides = []

    for start, stop in zip(stops[:-1], stops[1:], strict=True):
        chain = contour[np.arange(start, stop + 1) % len(contour)]
        distance = np.concatenate(
            ([0], np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=-1)))
        )
        positions = np.linspace(0, distance[-1], points_per_side)
        side = np.column_stack(
            [
                np.interp(positions, distance, chain[:, dimension])
                for dimension in range(2)
            ]
        )
        sides.append(side)

    return CylinderEvidence(
        contour[indices].copy(), tuple(sides), chains, tuple(image_hw)
    )


class CylinderScanner:
    def __init__(
        self, *, use_content=True, maximum_evaluations=120, maximum_output_edge=4000
    ):
        if type(maximum_evaluations) is not int or maximum_evaluations < 1:
            raise ValueError("A positive optimizer evaluation limit is required")

        self.use_content = bool(use_content)
        self.maximum_evaluations = maximum_evaluations
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {}
        self.receipt = {
            "architecture": "uncalibrated arc-length generalized-cylinder surface",
            "uses_learned_weights": False,
            "surface": "nine tangent-angle knots with a fixed rotational gauge",
            "camera": "pose and focal length inferred jointly from RGB evidence",
            "physical_page_size_supplied": False,
            "boundary": "RGB contrast contour and its four curved sides",
            "content": (
                "scored connected-character chains"
                if self.use_content
                else "disabled control"
            ),
            "bending_axes": 2,
            "focal_initializations": [0.7, 1.4, 2.8],
            "maximum_evaluations": maximum_evaluations,
            "maximum_output_edge": maximum_output_edge,
            "input_contract": ["ordinary unmarked RGB photograph"],
        }

    def scan(self, photo):
        started = time.monotonic()
        image = as_float_image(photo, copy=False)

        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Cylinder scanning requires an ordinary RGB photograph")

        outline = detect_contrast_outline(image)
        chains, cue_diagnostics = extract_structure_chains(image, outline)
        evidence = boundary_evidence(outline, chains, image.shape[:2])
        solution = fit_cylinder(
            evidence,
            use_content=self.use_content,
            maximum_evaluations=self.maximum_evaluations,
        )
        y, x = np.meshgrid(np.linspace(0, 1, 89), np.linspace(0, 1, 61), indexing="ij")
        material = np.stack((x, y), axis=-1)
        projected, depth = project_surface(solution["parameters"], material)

        if np.min(depth) <= 0.05:
            raise ValueError("The fitted cylindrical page crosses its inferred camera")

        grid = source_photo(projected, image.shape[:2])
        _, _, focal, height, angles = decode_parameters(solution["parameters"])
        ratio = 1 / height
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        orientation = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, orientation).copy()

        if orientation % 2:
            ratio = 1 / ratio

        diagnostics = {
            "architecture": self.receipt["architecture"],
            "uses_learned_weights": False,
            "camera_intrinsics_supplied": False,
            "physical_page_dimensions_supplied": False,
            "cues": cue_diagnostics,
            "content_enabled": self.use_content,
            "source_cue_xy": np.concatenate(
                list(evidence.sides)
                + ([chain["xy"] for chain in chains] if self.use_content else [])
            ).tolist(),
            "actual_scored_chains": [
                {**chain, "xy": chain["xy"].tolist()} for chain in chains
            ],
            "selected_surface": {
                "parameters": solution["parameters"].tolist(),
                "tangent_angles_radians": angles.tolist(),
                "focal_over_source_long_edge": float(focal),
                "width_over_height": float(ratio),
                "bend_axis_quarter_turn": solution["turn"],
                "objective": solution["objective"],
                "evaluations": int(solution["evaluations"]),
                "converged": solution["converged"],
            },
            "candidate_surfaces": solution["candidates"],
            "failed_candidates": solution["failed_candidates"],
            "orientation_quarter_turns": orientation,
            "timing_ms": {"geometry_total": (time.monotonic() - started) * 1000},
        }
        result = render_geometry_prediction(
            image,
            grid,
            ratio,
            diagnostics=diagnostics,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["diagnostics"]["timing_ms"]["geometry_total"] = (
            time.monotonic() - started
        ) * 1000
        return result
