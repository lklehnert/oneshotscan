"""Complete ordinary-RGB scanner using learned categorical deformation patches."""

from pathlib import Path
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.geometry.deformation_tokens import RGBDeformationTokens, TokenConfig
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class DeformationTokenScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        checkpoint = Path(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        identity = payload["identity"]

        if identity["schema"] != "oneshotscan-deformation-tokens-v1":
            raise ValueError("The scanner requires a deformation-token checkpoint")

        config = TokenConfig(**identity["config"])
        books = payload["model"]["codec.books"]
        self.model = RGBDeformationTokens(config, books).to(device).eval()
        self.model.load_state_dict(payload["model"], strict=True)
        self.config = config
        self.device = device
        self.maximum_output_edge = maximum_output_edge
        self.model_hashes = {"deformation_tokens": file_hash(checkpoint)}
        self.receipt = {
            "family": "rgb-conditioned residual-vector-quantized deformation patches",
            "training_identity": identity,
            "training_step": payload["step"],
            "inference": "RGB predicts affine pose, page proportion and hard shape codes",
            "boundary": "decoded complete-map perimeter",
            "source_resampling": "classical bilinear original-pixel sampling",
            "prior_coarse_model": None,
            "runtime_device": {
                "requested": str(device),
                "cuda_name": (
                    torch.cuda.get_device_name()
                    if str(device).startswith("cuda")
                    else None
                ),
            },
        }

    def scan(self, photo):
        start = time.perf_counter()
        source = as_float_image(photo, copy=False)

        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("The scanner requires an ordinary RGB photograph")

        resized = cv2.resize(
            source,
            (self.config.image_edge,) * 2,
            interpolation=cv2.INTER_AREA,
        )
        image = torch.from_numpy(resized.transpose(2, 0, 1).copy())
        image = image[None].to(self.device)

        with torch.no_grad():
            prediction = self.model(image)
            normalized = prediction["grid"][0].permute(1, 2, 0).cpu().numpy()
            log_aspect = float(prediction["log_aspect"][0].cpu())
            codes = prediction["indices"][0].cpu().numpy()

        if not np.isfinite(log_aspect) or abs(log_aspect) > 2.99:
            raise ValueError("Predicted page proportion is outside supported limits")

        grid = (normalized + 1) * np.array(source.shape[1::-1]) / 2 - 0.5
        corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
        turns = int(np.argmin(corners.sum(-1)))
        grid = np.rot90(grid, turns).copy()
        ratio = float(np.exp(log_aspect))

        if turns % 2:
            ratio = 1 / ratio

        diagnostics = {
            "uses_learned_weights": True,
            "uses_learned_heatmap": False,
            "categorical_shape_codes": codes.tolist(),
            "token_hw": list(self.config.token_hw),
            "residual_stages": self.config.stages,
            "vocabulary_per_stage": self.config.vocabulary,
            "supplied_geometry_at_inference": False,
            "native_material_quarter_turns_ccw": turns,
            "material_origin_rule": "minimum predicted native-source corner x+y",
            "timing_ms": {"geometry_total": (time.perf_counter() - start) * 1000},
        }
        result = render_geometry_prediction(
            source,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
        result["geometry_parameters"] = {"shape_code_indices": codes}
        return result

    def resource_snapshot(self):
        cuda = str(self.device).startswith("cuda")
        return {
            "device": torch.cuda.get_device_name() if cuda else "cpu",
            "cuda_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if cuda else 0
            ),
            "model_parameters": sum(value.numel() for value in self.model.parameters()),
            "codebook_values": self.model.codec.books.numel(),
        }
