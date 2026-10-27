"""Photo-only inference for the recurrent backward-coordinate experiment."""

import torch

from oneshotscan.geometry.map_inference import predict_backward_map
from oneshotscan.geometry.recurrent import load_recurrent_checkpoint


class RecurrentGridPredictor:
    def __init__(self, checkpoint, *, device="cpu"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Recurrent mapping requires CPU or CUDA")

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA recurrent mapping requested but unavailable")

        self.model, self.metadata = load_recurrent_checkpoint(checkpoint)
        self.model.to(device).eval()

    def predict(self, photo, boundary, aspect):
        return predict_backward_map(self.model, photo, boundary)
