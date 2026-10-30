"""Complete RGB scanners using intrinsic metrics and classical source resampling."""

from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np

from oneshotscan.geometry.contrast_outline import (
    complete_page_source_mesh,
    detect_contrast_outline,
    outline_from_foreground,
)
from oneshotscan.geometry.metric_rectangle import (
    invert_metric_rectangle,
    solve_metric_rectangle,
)
from oneshotscan.geometry.resample import as_float_image, bilinear_samples
from oneshotscan.geometry.spectral_metric import estimate_spectral_metric
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def _solve_prediction(
    photo,
    outline,
    coefficients,
    *,
    mesh_hw,
    output_grid_hw,
    maximum_output_edge,
    diagnostics,
    source_scale=None,
):
    mesh = complete_page_source_mesh(outline, mesh_hw)
    sampled, inside = bilinear_samples(coefficients, mesh.reshape(-1, 2))

    if not inside.all() or not np.isfinite(sampled).all():
        raise ValueError("The complete page mesh leaves the inferred metric field")

    rectangle = solve_metric_rectangle(mesh, sampled.reshape(mesh.shape))

    if rectangle.diagnostics["nonpositive_material_triangles"]:
        raise ValueError("The inferred material coordinates contain folded triangles")

    inverted = invert_metric_rectangle(rectangle, output_grid_hw)

    if not inverted.supported.all():
        raise ValueError(
            "The inverse metric solve leaves unsupported or ambiguous page points"
        )

    grid = inverted.source_xy
    predicted_mask = outline.mask
    sampled_nodes = mesh

    if source_scale is not None:
        scale = np.asarray(source_scale, dtype=float)
        grid = (grid + 0.5) * scale - 0.5
        sampled_nodes = (mesh + 0.5) * scale - 0.5
        predicted_mask = cv2.resize(
            predicted_mask.astype(np.uint8),
            photo.shape[1::-1],
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    details = {
        **diagnostics,
        "outline": outline.diagnostics,
        "metric_solve": rectangle.diagnostics,
        "inverse_metric_map": inverted.diagnostics,
        "mesh_hw": list(mesh_hw),
        "output_grid_hw": list(output_grid_hw),
        "inference_inputs": ["ordinary unmarked RGB"],
        "source_pixel_geometry": True,
    }
    result = render_geometry_prediction(
        photo,
        grid,
        rectangle.aspect_ratio,
        diagnostics=details,
        predicted_mask=predicted_mask,
        maximum_output_edge=maximum_output_edge,
    )
    result["metric"] = {
        "log_metric": coefficients,
        "frame_hw": list(coefficients.shape[:2]),
        "sampled_source_xy": sampled_nodes,
        "sampled_log_metric": sampled.reshape(mesh.shape),
        "material_coordinates": rectangle.material_uv,
    }
    return result


def scan_spectral_metric(
    photo,
    *,
    metric_method="spectral",
    mesh_hw=(129, 97),
    output_grid_hw=(177, 121),
    maximum_output_edge=4000,
):
    """Infer the complete page using contrast and frequency statistics, without ML."""
    if metric_method not in {"spectral", "isotropic-control"}:
        raise ValueError("Unknown untrained metric method")

    started = time.monotonic()
    source = as_float_image(photo, copy=False)
    outline = detect_contrast_outline(source)
    scale = min(source.shape[:2]) / 640
    patch_sigma = float(np.clip(9 * scale, 2, 64))
    shading_sigma = float(np.clip(4 * scale, 0.5, 32))

    if metric_method == "spectral":
        measured = estimate_spectral_metric(
            source, patch_sigma=patch_sigma, shading_sigma=shading_sigma
        )
        distance = cv2.distanceTransform(outline.mask.astype(np.uint8), cv2.DIST_L2, 5)
        interior = np.clip((distance - 1.5 * patch_sigma) / patch_sigma, 0, 1)
        coefficients = measured.log_metric * interior[..., None]
        confidence = measured.confidence * interior
        measurement = {
            **measured.diagnostics,
            "boundary_exclusion_patch_sigmas": 1.5,
            "boundary_confidence_ramp_patch_sigmas": 1.0,
        }
    else:
        coefficients = np.zeros((*source.shape[:2], 2), dtype=np.float32)
        confidence = np.zeros(source.shape[:2], dtype=np.float32)
        measurement = {
            "method": "isotropic source-plane control",
            "learned_parameters": 0,
        }

    diagnostics = {
        "backend": "intrinsic-frequency-metric-" + metric_method,
        "learned_parameters": 0,
        "metric_measurement": measurement,
        "camera_intrinsics_used": False,
        "supplied_page_dimensions_used": False,
    }
    result = _solve_prediction(
        source,
        outline,
        coefficients,
        mesh_hw=mesh_hw,
        output_grid_hw=output_grid_hw,
        maximum_output_edge=maximum_output_edge,
        diagnostics=diagnostics,
    )
    result["metric"]["measurement_confidence"] = confidence
    elapsed = time.monotonic() - started
    result["diagnostics"]["wall_seconds"] = elapsed
    result["diagnostics"]["timing_ms"] = {"total": elapsed * 1000}
    return result


class LearnedMetricScanner:
    """RGB-only metric and foreground prediction followed by the same linear solve."""

    def __init__(
        self,
        checkpoint,
        *,
        device="cuda",
        expected_sha256=None,
        mesh_hw=(129, 97),
        output_grid_hw=(177, 121),
        maximum_output_edge=4000,
    ):
        import torch

        from oneshotscan.geometry.metric_estimator import MetricEstimator

        if device not in {"cpu", "cuda"}:
            raise ValueError("Metric scanner device must be cpu or cuda")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "The requested CUDA runtime is unavailable; no CPU fallback"
            )

        checkpoint = Path(checkpoint)
        digest = sha256(checkpoint.read_bytes()).hexdigest()

        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("The metric checkpoint differs from its selected identity")

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        configuration = payload["configuration"]
        identity = sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

        if (
            configuration.get("schema") != "oneshotscan-intrinsic-metric-training-v1"
            or identity != payload["identity_sha256"]
        ):
            raise ValueError(
                "The metric checkpoint has an invalid architecture or protocol identity"
            )

        self.model = MetricEstimator(configuration["base_channels"]).to(device).eval()
        self.model.load_state_dict(payload["model"])
        self.input_size = configuration["input_size"]
        self.device = device
        self.mesh_hw = mesh_hw
        self.output_grid_hw = output_grid_hw
        self.maximum_output_edge = maximum_output_edge
        self.checkpoint_sha256 = digest
        self.training_identity_sha256 = identity
        self.training_captures = len(configuration["training_ids"])

    def __call__(self, photo):
        import torch

        started = time.monotonic()
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[-1] != 3:
            raise ValueError(
                "The learned metric scanner requires an ordinary RGB photo"
            )

        small = cv2.resize(
            source, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
        )
        image = torch.from_numpy(small.transpose(2, 0, 1).copy())[None].to(self.device)

        with torch.inference_mode():
            prediction = self.model(image)
            coefficients = prediction["log_metric"][0].cpu().numpy().transpose(1, 2, 0)
            probability = (
                torch.sigmoid(prediction["foreground_logits"])[0, 0].cpu().numpy()
            )

        outline = outline_from_foreground(small, probability)
        diagnostics = {
            "backend": "rgb-intrinsic-metric-v1",
            "checkpoint_sha256": self.checkpoint_sha256,
            "training_identity_sha256": self.training_identity_sha256,
            "training_captures": self.training_captures,
            "inference_input_hw": [self.input_size, self.input_size],
            "source_resize_convention": "pixel centers: (resized_xy + 0.5) * scale - 0.5",
            "aspect_source": "metric-coordinate energy ratio; no supplied dimensions",
            "camera_intrinsics_used": False,
        }
        result = _solve_prediction(
            source,
            outline,
            coefficients,
            mesh_hw=self.mesh_hw,
            output_grid_hw=self.output_grid_hw,
            maximum_output_edge=self.maximum_output_edge,
            diagnostics=diagnostics,
            source_scale=np.asarray(source.shape[1::-1]) / self.input_size,
        )
        result["metric"]["predicted_foreground_probability"] = probability
        elapsed = time.monotonic() - started
        result["diagnostics"]["wall_seconds"] = elapsed
        result["diagnostics"]["timing_ms"] = {"total": elapsed * 1000}
        return result
