"""Weight-free complete-page scanning with optional natural print phase cues."""

import time

import cv2
import numpy as np

from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
)
from oneshotscan.geometry.print_lattice import (
    invert_phase_chart,
    phase_displacement,
)
from oneshotscan.geometry.resample import as_float_image, bilinear_samples
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def sample_material_grid(grid, material_uv):
    sampled, valid = bilinear_samples(
        grid, material_uv * (np.asarray(grid.shape[1::-1]) - 1)
    )

    if not valid.all() or not np.isfinite(sampled).all():
        raise ValueError("The print chart leaves the detected complete page mesh")

    return sampled


def mesh_proportion(grid):
    across = np.linalg.norm(np.diff(grid, axis=1), axis=-1).sum(axis=1)
    down = np.linalg.norm(np.diff(grid, axis=0), axis=-1).sum(axis=0)
    return float((across[0] + across[-1]) / (down[0] + down[-1]))


class PrintLatticeScanner:
    def __init__(
        self,
        *,
        use_phase=True,
        maximum_raster_edge=1600,
        maximum_output_edge=4000,
    ):
        if type(maximum_raster_edge) is not int or maximum_raster_edge < 128:
            raise ValueError("Print phase needs a raster edge of at least 128")

        self.use_phase = use_phase
        self.maximum_raster_edge = maximum_raster_edge
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {}
        self.receipt = {
            "method": (
                "natural-print-lattice-phase"
                if use_phase
                else "print-lattice-boundary-control"
            ),
            "uses_learned_weights": False,
            "maximum_raster_edge": maximum_raster_edge,
            "maximum_output_edge": maximum_output_edge,
            "phase_bandwidth_cycles_per_pixel": 0.02,
            "minimum_peak_power_fraction": 0.002,
            "minimum_peak_prominence": 15,
            "minimum_carrier_angle_sine": 0.4,
        }

    def scan(self, photo):
        start = time.monotonic()
        photo = as_float_image(photo, copy=False)
        outline = detect_contrast_outline(photo)
        initial = complete_page_source_mesh(outline, (89, 61))
        ratio = mesh_proportion(initial)
        grid = initial
        phase_status = {"status": "disabled for matched boundary control"}
        cue_xy = np.empty((0, 2))
        parameters = {}

        if self.use_phase:
            native_across = np.linalg.norm(np.diff(initial[0], axis=0), axis=-1).sum()
            native_down = np.linalg.norm(np.diff(initial[:, 0], axis=0), axis=-1).sum()
            width = max(64, round(native_across))
            height = max(64, round(native_down))
            scale = min(1, self.maximum_raster_edge / max(height, width))
            width, height = max(64, round(width * scale)), max(
                64, round(height * scale)
            )
            v, u = np.meshgrid(
                np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij"
            )
            material = np.stack((u, v), axis=-1)
            source = sample_material_grid(initial, material)
            coarse = cv2.remap(
                photo,
                source[..., 0].astype(np.float32),
                source[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

            try:
                displacement, supported, phase_status = phase_displacement(coarse)
                inverse = invert_phase_chart(displacement, initial.shape[:2])
                grid = sample_material_grid(initial, inverse)
                locations = np.argwhere(supported[::32, ::32]) * 32
                cue_xy = source[locations[:, 0], locations[:, 1]][:1024]
                phase_status = {
                    **phase_status,
                    "status": "applied",
                    "coarse_raster_hw": [height, width],
                }
                parameters = {
                    "print_phase_displacement_coarse_px": displacement.astype(
                        np.float32
                    ),
                    "print_phase_support": supported,
                }
            except ValueError as error:
                phase_status = {
                    "status": "no admissible phase correction; unchanged boundary mesh",
                    "reason": str(error),
                    "coarse_raster_hw": [height, width],
                }

        diagnostics = {
            "backend": self.receipt["method"],
            "uses_learned_weights": False,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "source_cue_xy": cue_xy.tolist(),
            "phase": phase_status,
            "boundary": outline.diagnostics,
            "aspect_method": "mean detected opposite-side arclength ratio",
            "timing_ms": {"geometry_total": (time.monotonic() - start) * 1000},
        }
        result = render_geometry_prediction(
            photo,
            grid,
            ratio,
            diagnostics=diagnostics,
            predicted_mask=outline.mask,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = parameters
        return result
