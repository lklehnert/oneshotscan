"""Weight-free reconstruction from RGB boundaries and relative motif affines."""

import time

import numpy as np

from oneshotscan.geometry.affine_chart import (
    AffineRelation,
    invert_affine_chart,
    solve_affine_chart,
)
from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
)
from oneshotscan.geometry.repeated_motifs import (
    detect_printed_motifs,
    match_repeated_motifs,
    source_affine,
)
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def boundary_observations(mesh):
    rows, columns = mesh.shape[:2]
    points = np.concatenate((mesh[0], mesh[:, -1], mesh[-1], mesh[:, 0]))
    axes = np.repeat([1, 0, 1, 0], [columns, rows, columns, rows])
    values = np.repeat([0.0, 1.0, 1.0, 0.0], [columns, rows, columns, rows])
    return points, axes, values


def supported_affine_relations(motifs, matches, *, maximum_relations):
    """Select cycle-supported local observations; no geometry labels are used."""
    supported = [
        match
        for match in matches
        if match.triangle_cycles > 0
        and match.triangle_cycle_rms is not None
        and match.triangle_cycle_rms <= 0.5
        and match.inverse_cycle_rms <= 0.5
        and match.correlation >= 0.97
    ]
    supported.sort(
        key=lambda match: (
            -match.triangle_cycles,
            -match.correlation,
            match.triangle_cycle_rms,
            match.first,
            match.second,
        )
    )
    relations = []

    for match in supported:
        affine = source_affine(motifs[match.first], motifs[match.second], match)[:2, :2]

        if (
            not np.isfinite(affine).all()
            or np.linalg.det(affine) <= 1e-8
            or np.linalg.cond(affine) > 20
        ):
            continue

        confidence = np.clip((match.correlation - 0.97) / 0.03, 0.05, 1.0)
        confidence /= (1 + match.triangle_cycle_rms) ** 2
        relations.append(
            AffineRelation(
                motifs[match.first].source_xy.copy(),
                motifs[match.second].source_xy.copy(),
                affine.copy(),
                float(confidence),
            )
        )

        if len(relations) == maximum_relations:
            break

    return relations


class AffineRelationScanner:
    def __init__(
        self,
        *,
        use_relations=True,
        grid_hw=(25, 19),
        maximum_motifs=600,
        maximum_relations=400,
        maximum_output_edge=4000,
    ):
        if (
            type(use_relations) is not bool
            or len(grid_hw) != 2
            or any(type(size) is not int or not 3 <= size <= 129 for size in grid_hw)
            or type(maximum_motifs) is not int
            or not 3 <= maximum_motifs <= 1500
            or type(maximum_relations) is not int
            or not 1 <= maximum_relations <= 2000
            or type(maximum_output_edge) is not int
            or maximum_output_edge < 128
        ):
            raise ValueError("Affine-relation scanner settings are invalid")

        self.use_relations = use_relations
        self.grid_hw = tuple(grid_hw)
        self.maximum_motifs = maximum_motifs
        self.maximum_relations = maximum_relations
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {}
        self.uses_learned_weights = False
        self.receipt = {
            "method": "integrable photo-to-paper chart from relative affine observations",
            "uses_learned_weights": False,
            "uses_ml_runtime": False,
            "uses_ocr": False,
            "uses_reference_document": False,
            "uses_fixed_font_template": False,
            "uses_supplied_camera_intrinsics": False,
            "uses_supplied_page_dimensions": False,
            "relative_affine_constraints_enabled": use_relations,
            "shared_front_ends": "existing RGB contrast outline and within-photo motif registration",
            "new_component": "joint robust integrable chart and complete-domain inversion",
            "grid_hw": list(grid_hw),
            "maximum_motifs": maximum_motifs,
            "maximum_relations": maximum_relations,
            "resampling": "classical bilinear reads of original source pixels",
            "boundary_constraints": "one known material axis per side; no boundary arclength labels",
            "aspect": "inferred ratio of opposing source-boundary arclengths",
        }

    def select_relations(self, photo, motifs, matches):
        relations = supported_affine_relations(
            motifs, matches, maximum_relations=self.maximum_relations
        )
        return relations, {"rule": "untrained inverse and triangle cycle support"}

    def scan(self, photo):
        started = time.perf_counter()
        photo = as_float_image(photo, copy=False)
        outline = detect_contrast_outline(photo)
        mesh = complete_page_source_mesh(outline, grid_hw=(65, 49))
        corners = mesh[[0, 0, -1, -1], [0, -1, -1, 0]]
        boundary_xy, boundary_axes, boundary_values = boundary_observations(mesh)
        relations = []
        matching_diagnostics = {
            "candidate_pairs": 0,
            "registered_pairs": 0,
            "cyclic_pairs": 0,
        }
        motif_count = 0

        if self.use_relations:
            motifs = detect_printed_motifs(
                photo, maximum_edge=2048, maximum_motifs=self.maximum_motifs
            )
            detection_diagnostics = {
                "detected_motifs": len(motifs),
                "maximum_edge": 2048,
                "maximum_motifs": self.maximum_motifs,
            }
            retained = []

            for motif in motifs:
                x, y = np.rint(motif.source_xy).astype(int)

                if (
                    0 <= x < photo.shape[1]
                    and 0 <= y < photo.shape[0]
                    and outline.mask[y, x]
                ):
                    retained.append(motif)

            motif_count = len(retained)
            matches, matching_diagnostics = match_repeated_motifs(
                retained, neighbors=4, minimum_correlation=0.97
            )
            relations, selection_diagnostics = self.select_relations(
                photo, retained, matches
            )
            matching_diagnostics["selection"] = selection_diagnostics
            matching_diagnostics["detection"] = detection_diagnostics

        chart = solve_affine_chart(
            corners,
            boundary_xy,
            boundary_axes,
            boundary_values,
            relations,
            grid_hw=self.grid_hw,
            validation_xy=mesh[::2, ::2].reshape(-1, 2),
        )
        grid, inverse_diagnostics = invert_affine_chart(chart)
        width = 0.5 * (
            np.linalg.norm(np.diff(mesh[0], axis=0), axis=1).sum()
            + np.linalg.norm(np.diff(mesh[-1], axis=0), axis=1).sum()
        )
        height = 0.5 * (
            np.linalg.norm(np.diff(mesh[:, 0], axis=0), axis=1).sum()
            + np.linalg.norm(np.diff(mesh[:, -1], axis=0), axis=1).sum()
        )
        cue_points = list(boundary_xy)

        for relation in relations:
            cue_points.extend((relation.first_xy, relation.second_xy))

        diagnostics = {
            "method": self.receipt,
            "uses_learned_weights": self.uses_learned_weights,
            "motifs_inside_detected_page": motif_count,
            "motif_registration": matching_diagnostics,
            "chart": chart.diagnostics,
            "inverse": inverse_diagnostics,
            "source_cue_xy": np.asarray(cue_points).tolist(),
            "timing_ms": {"geometry": (time.perf_counter() - started) * 1000},
        }
        result = render_geometry_prediction(
            photo,
            grid,
            float(width / max(height, 1e-8)),
            diagnostics=diagnostics,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {
            "forward_chart": chart.field,
            "forward_source_domain": chart.domain,
            "affine_relation_first_xy": np.asarray(
                [relation.first_xy for relation in relations]
            ).reshape(-1, 2),
            "affine_relation_second_xy": np.asarray(
                [relation.second_xy for relation in relations]
            ).reshape(-1, 2),
            "affine_relation_matrices": np.asarray(
                [relation.second_from_first for relation in relations]
            ).reshape(-1, 2, 2),
            "affine_relation_confidences": np.asarray(
                [relation.confidence for relation in relations]
            ),
        }
        result["diagnostics"]["timing_ms"]["geometry_total"] = (
            time.perf_counter() - started
        ) * 1000
        return result
