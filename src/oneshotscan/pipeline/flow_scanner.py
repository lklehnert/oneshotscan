"""Ordinary-photo inference with the fresh geometry probability-flow model."""

from time import perf_counter

import cv2
import numpy as np
import torch

from oneshotscan.geometry.flow_matching import sample_geometry
from oneshotscan.geometry.heuristic_evidence import rgb_u8
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction
from oneshotscan.pipeline.new_method_assets import load_new_method


def letterbox_rgb(photo, size):
    """Preserve square-pixel source proportions and record the inverse transform."""
    rgb_u8(photo)
    source = as_float_image(photo, copy=False)

    if type(size) is not int or size < 32:
        raise ValueError("RGB conditioning needs an integer size >=32")

    source_hw = np.asarray(source.shape[:2])
    scale = min(size / source_hw)
    fitted_hw = np.maximum(2, np.rint(source_hw * scale).astype(int))
    offset_hw = (size - fitted_hw) // 2
    border = np.concatenate((source[0], source[-1], source[:, 0], source[:, -1]))
    background = np.median(border, axis=0)
    canvas = np.empty((size, size, 3), dtype=np.float32)
    canvas[:] = background
    top, left = offset_hw
    height, width = fitted_hw
    canvas[top : top + height, left : left + width] = cv2.resize(
        source, tuple(fitted_hw[::-1]), interpolation=cv2.INTER_AREA
    )
    return canvas, {
        "source_hw": source_hw.tolist(),
        "fitted_hw": fitted_hw.tolist(),
        "offset_hw": offset_hw.tolist(),
        "input_size": size,
    }


def unletterbox_coordinates(normalized_xy, receipt):
    coordinates = np.asarray(normalized_xy, dtype=float)
    size = receipt["input_size"]
    fitted = np.asarray(receipt["fitted_hw"])[::-1]
    original = np.asarray(receipt["source_hw"])[::-1]
    offset = np.asarray(receipt["offset_hw"])[::-1]
    canvas_pixels = (coordinates + 1) * (size / 2) - 0.5
    return (canvas_pixels - offset + 0.5) * (original / fitted) - 0.5


class FlowGeometryScanner:
    """Generate a coordinate field, then sample the complete original photograph."""

    def __init__(self, checkpoint, *, device="cpu", steps=64, seed=1741):
        if type(steps) is not int or steps < 1 or type(seed) is not int:
            raise ValueError(
                "Flow inference requires positive steps and an integer seed"
            )

        self.model, self.receipt = load_new_method(
            checkpoint, method="geometry-flow", device=device
        )
        self.device = device
        self.steps = steps
        self.seed = seed
        self.model_hashes = {"geometry_flow": self.receipt["checkpoint_sha256"]}

    @torch.no_grad()
    def predict(self, photo, *, steps=None, seed=None):
        canvas, transform = letterbox_rgb(photo, self.receipt["input_size"])
        tensor = torch.from_numpy(canvas.transpose(2, 0, 1).copy())[None].to(
            self.device
        )
        state, aspect = sample_geometry(
            self.model,
            tensor,
            grid_hw=tuple(self.receipt["target_grid_hw"]),
            steps=self.steps if steps is None else steps,
            seed=self.seed if seed is None else seed,
        )
        raw = state[0].permute(1, 2, 0).cpu().numpy()
        grid = unletterbox_coordinates(raw, transform)
        log_aspect = float(aspect[0])

        if not np.isfinite(log_aspect) or abs(log_aspect) > np.log(20):
            raise ValueError(
                "The generated page proportion is outside the supported numerical range"
            )

        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        origin = int(np.argmin(corners.sum(axis=-1)))
        grid = np.rot90(grid, origin).copy()

        if origin % 2:
            log_aspect = -log_aspect

        return (
            grid,
            float(np.exp(log_aspect)),
            {
                "letterbox": transform,
                "generated_origin_rotation": origin,
                "sampling_steps": self.steps if steps is None else steps,
                "sampling_seed": self.seed if seed is None else seed,
                "sampling_solver": "fixed-step second-order Heun",
                "sampling_space": "source coordinates and log aspect; no image generation",
                "map_topology_guaranteed_by_probability_flow": False,
            },
        )

    def scan(self, photo):
        started = perf_counter()
        grid, ratio, sampling = self.predict(photo)
        prediction_seconds = perf_counter() - started
        result = render_geometry_prediction(
            photo,
            grid,
            ratio,
            diagnostics={
                "method": "RGB conditional geometry flow matching",
                "checkpoint": self.receipt,
                **sampling,
                "prediction_seconds": prediction_seconds,
                "boundary_source": "generated complete-page perimeter",
                "coarse_checkpoint_used": False,
            },
        )
        result["diagnostics"]["timing_ms"] = {
            "geometry_total": (perf_counter() - started) * 1000
        }
        return result
