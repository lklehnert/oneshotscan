"""RGB-only rectification with a numerically fitted, non-learned sheet mesh."""

from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from oneshotscan.geometry.developable_mesh import mesh_structure
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.mesh_evidence import extract_mesh_evidence
from oneshotscan.geometry.mesh_fitting import fit_isometric_sheet
from oneshotscan.geometry.resample import as_float_image, resample_bilinear_tiled
from oneshotscan.pipeline.heuristic_scanner import (
    _output_shape,
    classical_illumination,
)


def render_mesh_prediction(photo, fitted, evidence, *, maximum_output_edge=4000):
    source = as_float_image(photo, copy=False)
    camera = fitted.camera

    if (
        source.ndim != 3
        or source.shape[2] != 3
        or source.shape[:2] != tuple(camera.image_hw)
        or evidence.mask.shape != source.shape[:2]
        or not evidence.mask.any()
        or type(maximum_output_edge) is not int
        or maximum_output_edge < 128
    ):
        raise ValueError(
            "RGB source, fitted mesh and evidence must share an image frame"
        )

    projected = camera.grid(camera.vertices.shape[:2])

    if (
        not np.isfinite(projected).all()
        or np.abs(projected).max() > max(source.shape[:2]) * 32
    ):
        raise ValueError("The fitted mesh projection is non-finite or unbounded")

    topology = camera.topology()
    output_hw = _output_shape(camera, maximum_output_edge)
    xy = camera.grid(output_hw).astype(np.float32)
    valid = (
        (xy[..., 0] >= 0)
        & (xy[..., 0] <= source.shape[1] - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] <= source.shape[0] - 1)
    )
    support = np.ones(output_hw, dtype=np.float32)
    faces, _, _ = mesh_structure(camera.vertices.shape[:2])
    footprint = np.zeros(source.shape[:2], dtype=np.uint8)

    for triangle in projected.reshape(-1, 2)[faces]:
        cv2.fillConvexPoly(footprint, np.rint(triangle).astype(np.int32), 1)

    overlap = np.count_nonzero((footprint > 0) & evidence.mask)
    coverage = overlap / max(np.count_nonzero(evidence.mask), 1)
    map_diagnostics = {
        "method": "exact material-triangle 3D interpolation followed by perspective projection",
        "source_hw": list(source.shape[:2]),
        "output_hw": list(output_hw),
        "predicted_mask_footprint_coverage": float(coverage),
        "full_page_extent": "complete fitted material rectangle; no cropping or padding",
        "topology": topology,
    }
    backward = BackwardMap(
        xy, valid, support, map_diagnostics, source_mask=evidence.mask
    )
    sampled = resample_bilinear_tiled(source, backward)
    backward = BackwardMap(
        xy, sampled.valid, support, map_diagnostics, source_mask=evidence.mask
    )
    illumination, corrected = classical_illumination(sampled.image, sampled.valid)
    grid = camera.grid((177, 121)).astype(np.float32)
    diagnostics = {
        "method": "heuristic-isometric-mesh",
        "uses_learned_weights": False,
        "uses_supplied_camera_intrinsics": False,
        "evidence": evidence.diagnostics,
        "physical_fit": fitted.diagnostics,
        "topology": topology,
        "output_hw": list(output_hw),
        "valid_fraction": float(sampled.valid.mean()),
        "illumination_method": "classical bright-pixel envelope in encoded RGB",
    }
    return {
        "grid": {"xy": grid, "diagnostics": fitted.diagnostics},
        "boundary": {"mask": evidence.mask},
        "aspect": {"width_over_height": 1 / camera.height},
        "restoration": SimpleNamespace(
            backward=backward,
            result=sampled,
            illumination=illumination,
            corrected=corrected,
        ),
        "diagnostics": diagnostics,
        "geometry_parameters": {
            "sheet_vertices_camera_xyz": camera.vertices,
            "sheet_focal_px": np.array(camera.focal),
            "sheet_height_to_width": np.array(camera.height),
            "sheet_source_hw": np.asarray(camera.image_hw),
        },
    }


class MeshGeometryScanner:
    """Optimize each photograph independently; this class accepts no checkpoint."""

    def __init__(
        self,
        *,
        device="cpu",
        feature_edge=1400,
        maximum_output_edge=4000,
        resolutions=((9, 7), (17, 13), (33, 25)),
        focal_scales=(0.7, 1.4, 2.8),
        maximum_iterations=40,
    ):
        if (
            type(feature_edge) is not int
            or feature_edge < 128
            or type(maximum_output_edge) is not int
            or maximum_output_edge < 128
            or type(maximum_iterations) is not int
            or maximum_iterations < 1
        ):
            raise ValueError(
                "Invalid classical mesh scanner resolution or iteration limit"
            )

        self.device = device
        self.feature_edge = feature_edge
        self.maximum_output_edge = maximum_output_edge
        self.resolutions = resolutions
        self.focal_scales = focal_scales
        self.maximum_iterations = maximum_iterations
        self.receipt = {
            "method": "heuristic-mesh",
            "uses_learned_weights": False,
            "training_captures": 0,
            "learned_parameters": 0,
            "checkpoint_sha256": None,
            "optimization": "per-photo physical vertices, focal length, aspect and trace levels",
            "camera_prior": "image-center principal point, square pixels, zero distortion",
            "resolutions": [list(resolution) for resolution in resolutions],
            "focal_scale_initializations": list(focal_scales),
            "maximum_iterations_per_weight": maximum_iterations,
        }
        self.model_hashes = {}

    def scan(self, photo):
        started = perf_counter()
        source = as_float_image(photo, copy=False)
        evidence = extract_mesh_evidence(
            source, maximum_analysis_edge=self.feature_edge
        )
        detected = perf_counter()
        fitted = fit_isometric_sheet(
            evidence,
            source.shape[:2],
            resolutions=self.resolutions,
            focal_scales=self.focal_scales,
            maximum_iterations=self.maximum_iterations,
            device=self.device,
        )
        solved = perf_counter()
        result = render_mesh_prediction(
            source,
            fitted,
            evidence,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["diagnostics"]["timing_ms"] = {
            "features": (detected - started) * 1000,
            "physical_fit": (solved - detected) * 1000,
            "geometry_total": (perf_counter() - started) * 1000,
        }
        return result
