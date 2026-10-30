"""Source-pixel scanning with a single RGB-conditioned analytic spline map."""

import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from oneshotscan.geometry.resample import as_float_image
from oneshotscan.geometry.spline_bijection import RGBSplineBijection
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class SplineGeometryScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        if type(maximum_output_edge) is not int or maximum_output_edge < 128:
            raise ValueError("Invalid output edge limit")

        checkpoint = Path(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        configuration = payload["configuration"]
        identity = hashlib.sha256(
            json.dumps(configuration, sort_keys=True).encode()
        ).hexdigest()

        if payload["identity"] != identity or payload["step"] < 1:
            raise ValueError(
                "The spline checkpoint identity or training step is invalid"
            )

        model_source = Path(inspect.getfile(RGBSplineBijection))

        if configuration["model_source_sha256"] != file_sha256(model_source):
            raise ValueError("The trained spline implementation has changed")

        self.model = RGBSplineBijection(**configuration["model"])
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model = self.model.to(device).eval()
        self.device = torch.device(device)
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"spline_bijection": file_sha256(checkpoint)}
        self.receipt = {
            "method": "rgb-conditioned-rational-quadratic-bijection-v1",
            "checkpoint_identity": identity,
            "checkpoint_step": int(payload["step"]),
            "training_configuration": configuration,
            "input_hw": [256, 256],
            "learned_parameters": sum(p.numel() for p in self.model.parameters()),
            "geometry_grid_hw": [89, 61],
            "post_prediction_boundary_refitting": False,
            "invertible_map": "analytic triangular couplings and positive affine frame",
            "finite_sampling_warning": (
                "an injective analytic map can still be undersampled by its exported mesh"
            ),
        }

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    @torch.inference_mode()
    def scan(self, photo):
        started = perf_counter()
        image = as_float_image(photo, copy=False)
        resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        batch = torch.from_numpy(resized).permute(2, 0, 1)[None].to(self.device)
        encoded = self.model.encode(batch)
        v, u = torch.meshgrid(
            torch.linspace(0, 1, 89, device=self.device),
            torch.linspace(0, 1, 61, device=self.device),
            indexing="ij",
        )
        query = torch.stack((u, v), dim=-1).reshape(1, -1, 2)
        mapped_parts, logdet_parts = [], []

        for part in query.split(1024, dim=1):
            mapped, logdet = self.model.transform(part, encoded)
            mapped_parts.append(mapped)
            logdet_parts.append(logdet)

        normalized = torch.cat(mapped_parts, dim=1)[0].cpu().numpy()
        logdet = torch.cat(logdet_parts, dim=1)[0].cpu().numpy().reshape(89, 61)
        grid = normalized.reshape(89, 61, 2) * np.array(
            [image.shape[1] - 1, image.shape[0] - 1]
        )
        ratio = float(encoded["ratio"][0])
        inferred_at = perf_counter()
        diagnostics = {
            "method": self.receipt["method"],
            "uses_learned_weights": True,
            "source_cue_xy": [],
            "learned_heatmap": False,
            "geometric_extent": "complete predicted material square, including all four sides",
            "analytic_log_determinant_range": [
                float(logdet.min()),
                float(logdet.max()),
            ],
            "boundary_refitting": False,
            "timing_ms": {"geometry_total": (inferred_at - started) * 1000},
        }
        result = render_geometry_prediction(
            image,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {
            "analytic_log_determinant": logdet,
            "generated_material_uv": query[0].cpu().numpy().reshape(89, 61, 2),
            "predicted_normalized_source_xy": normalized.reshape(89, 61, 2),
        }
        result["diagnostics"]["timing_ms"]["render_and_illumination"] = (
            perf_counter() - inferred_at
        ) * 1000
        return result

    def resource_snapshot(self):
        return {
            "device": str(self.device),
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else 0
            ),
            "scope": "model loading and inference in the current scanner process",
        }
