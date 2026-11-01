"""RGB-only hard-categorical geometry with optional joint label inference."""

from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.joint_potential_training import load_model
from oneshotscan.geometry.joint_potentials import decode_joint, retained_candidates
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class JointPotentialScanner:
    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        joint=True,
        iterations=30,
        maximum_output_edge=4000,
    ):
        if type(joint) is not bool or type(iterations) is not int or iterations < 1:
            raise ValueError(
                "Joint decoding needs an explicit mode and positive iteration budget"
            )

        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("The maximum scan edge must be an integer of at least 128")

        self.checkpoint = Path(checkpoint)
        self.checkpoint_sha256 = file_hash(self.checkpoint)
        self.model, payload = load_model(self.checkpoint, device=device)
        self.device = device
        self.joint = joint
        self.iterations = iterations
        self.maximum_output_edge = maximum_output_edge
        self.training_step = payload["step"]
        self.model_hashes = {"joint_potentials": self.checkpoint_sha256}
        self.receipt = {
            "name": "joint-categorical" if joint else "unary-categorical",
            "configuration": self.model.config.to_dict(),
            "device": str(device),
            "joint_iterations": iterations if joint else 0,
            "maximum_output_edge": maximum_output_edge,
            "training_step": self.training_step,
            "initialization": "from scratch; no frozen prior geometry model",
            "input_contract": "ordinary unmarked RGB photograph only",
        }

    def resource_snapshot(self):
        return {
            "device": str(self.device),
            "parameters": (
                sum(parameter.numel() for parameter in self.model.parameters())
                if hasattr(self.model, "parameters")
                else None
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
        overview = cv2.resize(
            source, (config.image_edge, config.image_edge), interpolation=cv2.INTER_AREA
        )
        tensor = torch.from_numpy(overview.transpose(2, 0, 1).copy())[None].to(
            self.device
        )
        prediction = self.model(tensor)
        candidates, costs, _, aspects = retained_candidates(prediction, config)
        parameters = {
            "retained_source_candidates": candidates[0].cpu().numpy(),
            "retained_unary_costs": costs[0].cpu().numpy(),
        }

        if self.joint:
            maps, log_aspects, solver = decode_joint(
                prediction, config, iterations=self.iterations
            )
            points = maps[0]
            log_aspect = float(log_aspects[0])
            solver = solver[0]
        else:
            points = candidates[0, :, 0].cpu().numpy()
            log_aspect = float(aspects[0])
            solver = {
                "mode": "independent hard top-unary labels",
                "selected_non_top_unary_fraction": 0.0,
            }

        if not np.isfinite(log_aspect) or not np.log(0.05) <= log_aspect <= np.log(20):
            raise ValueError("The predicted page aspect is outside the supported range")

        scale = np.array([source.shape[1] - 1, source.shape[0] - 1])
        grid = points.reshape(*config.grid_hw, 2) * scale
        geometry_seconds = time.perf_counter() - started
        result = render_geometry_prediction(
            source,
            grid,
            float(np.exp(log_aspect)),
            maximum_output_edge=self.maximum_output_edge,
            diagnostics={
                "method": "joint-categorical" if self.joint else "unary-categorical",
                "uses_learned_weights": True,
                "checkpoint_sha256": self.checkpoint_sha256,
                "training_step": self.training_step,
                "geometry_input": "ordinary unmarked RGB only",
                "boundary": "implicit perimeter of the complete predicted material grid",
                "decoder": "hard retained source-site selection; no coordinate expectation",
                "joint_solver": solver,
                "energy_certificate_scope": "supplied finite retained costs only; does not certify photographic accuracy or topology",
                "timing_ms": {"geometry": geometry_seconds * 1000},
            },
        )
        result["diagnostics"]["timing_ms"]["total"] = (
            time.perf_counter() - started
        ) * 1000
        result["diagnostics"]["timing_ms"]["geometry_total"] = result["diagnostics"][
            "timing_ms"
        ]["total"]
        result["geometry_parameters"] = parameters
        return result
