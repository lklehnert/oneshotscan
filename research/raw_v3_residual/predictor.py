"""Load a globally selected checkpoint and expose the parent's frame predictor API."""

import json
from pathlib import Path

import torch

from oneshotscan.geometry.rgb_grid import RGBGridPredictor, UPSTREAM_CHECKPOINT_SHA256
from research.raw_v3_residual.experiment import sha256
from research.raw_v3_residual.model import NativeResidual, predict_original


class ResidualPredictor:
    def __init__(
        self,
        checkpoint,
        anchor_checkpoint="artifacts/models/uvdoc.pkl",
        *,
        device="cuda",
    ):
        path = Path(checkpoint)
        receipt = json.loads(path.with_suffix(".sha256.json").read_text())
        self.checkpoint_sha256 = sha256(path)
        if self.checkpoint_sha256 != receipt["sha256"]:
            raise ValueError("Residual checkpoint content hash changed")

        payload = torch.load(path, map_location="cpu", weights_only=True)
        self.model = NativeResidual()
        if (
            payload["config"]["network"] != self.model.config.to_dict()
            or payload["config"]["anchor_sha256"] != UPSTREAM_CHECKPOINT_SHA256
            or payload["step"] != receipt["step"]
        ):
            raise ValueError(
                "Incompatible residual architecture, anchor or checkpoint receipt"
            )

        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.to(device).eval()

        self.anchor = RGBGridPredictor(anchor_checkpoint, device=device)
        self.training_step = payload["step"]

    def predict_frame(self, photo):
        anchor = self.anchor.predict_frame(photo)
        xy, diagnostic = predict_original(self.model, photo, anchor["xy"])

        return {
            "xy": xy,
            "grid_alignment": "endpoints",
            "shape_normalized": anchor["shape_normalized"],
            "diagnostics": {
                key: value
                for key, value in diagnostic.items()
                if key != "raw_proposal_xy"
            },
            "receipt": {
                "checkpoint_sha256": self.checkpoint_sha256,
                "anchor_sha256": self.anchor.checkpoint_sha256,
                "training_step": self.training_step,
                "selection": "one globally development-selected checkpoint; no per-capture labels",
            },
        }
