"""Scan ordinary RGB with categorical source addresses or its matched control."""

import time

import cv2
import numpy as np
import torch

from oneshotscan.geometry.radix_address import load_address_model
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


class SourceAddressScanner:
    def __init__(self, checkpoint, *, device="cpu", maximum_output_edge=4000):
        self.model = load_address_model(checkpoint, device)
        self.device = torch.device(device)
        self.maximum_output_edge = maximum_output_edge

    def scan(self, photo):
        start = time.monotonic()
        photo = as_float_image(photo, copy=False)
        edge = self.model.config.input_edge
        resized = cv2.resize(photo, (edge, edge), interpolation=cv2.INTER_AREA)
        image = torch.from_numpy(resized.transpose(2, 0, 1).copy())
        image = image[None].to(self.device)

        with torch.inference_mode():
            unit_xy, log_aspect = self.model(image)

        grid = unit_xy[0].cpu().numpy() * np.asarray(photo.shape[1::-1]) - 0.5
        ratio = float(log_aspect[0].exp().cpu())
        diagnostics = {
            "backend": "categorical-source-address-" + self.model.config.mode,
            "inference_inputs": ["ordinary unmarked RGB photograph"],
            "uses_learned_weights": True,
            "geometry_annotations_at_inference": False,
            "source_address_levels": self.model.config.levels,
            "beam_width": self.model.config.beam_width,
            "fit_or_boundary_postprocessing": False,
            "timing_ms": {"geometry_total": (time.monotonic() - start) * 1000},
        }
        return render_geometry_prediction(
            photo,
            grid,
            ratio,
            diagnostics=diagnostics,
            maximum_output_edge=self.maximum_output_edge,
        )
