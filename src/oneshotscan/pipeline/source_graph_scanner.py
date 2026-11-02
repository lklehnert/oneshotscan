"""RGB-only source-region graph prediction with classical mesh inversion."""

from pathlib import Path
import time

import numpy as np
import torch

from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.evaluation.source_graph_training import file_hash, load_model
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.source_regions import (
    TriangleTransfer,
    pixel_coordinates,
    source_overview,
    source_regions,
)
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class SourceGraphScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("The maximum scan edge must be at least 128 pixels")

        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha256 = file_hash(self.checkpoint)
        self.model, payload = load_model(self.checkpoint, device=device)
        self.device = device
        self.maximum_output_edge = maximum_output_edge
        self.training_step = payload["step"]
        self.model_hashes = {"source_graph": self.checkpoint_sha256}
        self.receipt = {
            "name": "source-region-graph",
            "configuration": self.model.config.to_dict(),
            "device": str(device),
            "maximum_output_edge": maximum_output_edge,
            "training_step": self.training_step,
            "initialization": "from scratch; no earlier mapper weights",
            "input_contract": "ordinary unmarked RGB photograph only",
            "chart": "forward UV at RGB-selected source regions",
            "inverse": "piecewise-affine triangle transfer; complete page support required",
        }

    def resource_snapshot(self):
        return {
            "device": str(self.device),
            "parameters": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
            "cuda_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated()
                if str(self.device).startswith("cuda")
                else 0
            ),
        }

    @torch.no_grad()
    def scan(self, photo):
        started = time.perf_counter()
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("One ordinary RGB photograph is required")

        config = self.model.config
        overview = source_overview(source, image_edge=config.image_edge)
        regions = source_regions(
            overview,
            region_size=config.region_size,
            neighbor_count=config.neighbor_count,
        )
        tensors = (
            torch.from_numpy(overview.transpose(2, 0, 1).copy())[None],
            torch.from_numpy(regions.points)[None],
            torch.from_numpy(regions.attributes)[None],
            torch.from_numpy(regions.neighbors)[None],
            torch.ones((1, len(regions.points)), dtype=torch.bool),
        )
        prediction = self.model(*(value.to(self.device) for value in tensors))
        uv = prediction["uv"][0].cpu().numpy()
        foreground = prediction["foreground_logits"][0].sigmoid().cpu().numpy()
        log_aspect = float(prediction["log_aspect"][0])

        if not np.isfinite(log_aspect) or not np.log(0.05) <= log_aspect <= np.log(20):
            raise ValueError("The predicted page aspect is outside the supported range")

        inverse = TriangleTransfer(uv, regions.points, regions.faces, reject_flips=True)
        queries = unit_lattice((177, 121))
        recovered, supported = inverse(queries)

        if not supported.all():
            raise ValueError(
                "The predicted source graph does not support the complete page"
            )

        grid = pixel_coordinates(recovered, source.shape[:2])
        geometry_ms = (time.perf_counter() - started) * 1000
        result = render_geometry_prediction(
            source,
            grid,
            float(np.exp(log_aspect)),
            maximum_output_edge=self.maximum_output_edge,
            diagnostics={
                "method": "source-region-graph",
                "uses_learned_weights": True,
                "checkpoint_sha256": self.checkpoint_sha256,
                "training_step": self.training_step,
                "geometry_input": "ordinary unmarked RGB only",
                "boundary": "implicit complete UV domain inferred from RGB",
                "source_nodes": len(regions.points),
                "retained_inverse_triangle_fraction": len(inverse.faces)
                / inverse.total_faces,
                "node_foreground_probability_mean": float(foreground.mean()),
                "foreground_head_filters_geometry": False,
                "coordinate_convention": "edge-normalized source axes; half-pixel centers",
                "timing_ms": {"geometry": geometry_ms},
            },
        )
        result["diagnostics"]["timing_ms"]["total"] = (
            time.perf_counter() - started
        ) * 1000
        result["diagnostics"]["timing_ms"]["geometry_total"] = result["diagnostics"][
            "timing_ms"
        ]["total"]
        result["geometry_parameters"] = {
            "source_region_points": regions.points,
            "source_region_faces": regions.faces,
            "source_region_predicted_uv": uv,
            "source_region_foreground_probability": foreground,
        }
        return result
