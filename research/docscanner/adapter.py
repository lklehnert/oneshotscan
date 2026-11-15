"""Geometry-only DocScanner-L research adapter.

NON-COMMERCIAL / SHARE-ALIKE: same terms as the adjacent LICENSE.md, not the
main project's permissive license. Algorithm copyright Hao Feng 2024.
See README.md for exact source provenance and differences from upstream.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.geometry.resample import as_float_image
from oneshotscan.pipeline.raw_scan import sample_grid

from .model import DocScanner
from .seg import U2NETP


GEOMETRY_SHA256 = "1d907965aa5d8e99ea8d0891fb66d13bc4f23838547bac6f568d01d480ff8c8a"
SEGMENTATION_SHA256 = "cb79fdec55a5ed435dc74d8112aa9285d8213bae475022f711c709744fb19dd4"


def load_pinned(path, digest):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("DocScanner research checkpoint SHA256 mismatch")
    return torch.load(path, weights_only=True, map_location="cpu")


class DocScannerPredictor:
    checkpoint_sha256 = GEOMETRY_SHA256
    backend = "docscanner-L-noncommercial-research-adapter"

    def __init__(self, directory, *, device="cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA research inference requested but unavailable")
        directory = Path(directory)
        self.device = device
        self.model = DocScanner()
        self.model.load_state_dict(
            load_pinned(directory / "DocScanner-L.pth", GEOMETRY_SHA256), strict=True
        )
        self.mask = U2NETP(3, 1)
        state = load_pinned(directory / "seg.pth", SEGMENTATION_SHA256)
        state = {key.removeprefix("model."): value for key, value in state.items()}
        self.mask.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.mask.to(device).eval()

    def predict_frame(self, photo):
        photo = as_float_image(photo)
        h, w = photo.shape[:2]
        image = cv2.resize(photo, (288, 288))
        tensor = (
            torch.from_numpy(image.transpose(2, 0, 1).copy())[None]
            .float()
            .to(self.device)
        )
        with torch.inference_mode():
            mask = self.mask(tensor)[0] > 0.5
            backward = self.model(tensor * mask, iters=12, test_mode=True)
            normalized = ((2 * (backward / 286.8) - 1) * 0.99)[0]
            normalized = normalized.cpu().numpy().transpose(1, 2, 0)
        return {
            "xy": (normalized.astype(np.float64) + 1) * [w - 1, h - 1] / 2,
            "grid_alignment": "opencv",
            "geometry_diagnostics": {
                "license": "NON-COMMERCIAL; research/docscanner/LICENSE.md",
                "mask_sha256": SEGMENTATION_SHA256,
                "iterations": 12,
                "native_output_coordinate_blur": False,
            },
        }

    def coarse(self):
        return CoarsePredictor(self)


class CoarsePredictor:
    backend = "docscanner-L-noncommercial-fixed-lattice-research"

    def __init__(self, predictor):
        self.predictor = predictor
        self.checkpoint_sha256 = predictor.checkpoint_sha256

    def predict_frame(self, photo):
        result = self.predictor.predict_frame(photo)
        result["xy"] = sample_grid(
            result["xy"], uv_lattice((45, 31)), alignment="opencv"
        )
        result["grid_alignment"] = "endpoints"
        result["geometry_diagnostics"]["fixed_endpoint_projection_hw"] = [45, 31]
        return result
