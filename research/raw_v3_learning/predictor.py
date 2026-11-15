"""Research-only loading of globally selected, auditable fine-tuned geometry.

The production predictor's upstream hash pin is deliberately left unchanged.
This adapter accepts only the bounded experiment's own tensor-safe checkpoints.
"""

import hashlib
import json
from pathlib import Path

import torch

from oneshotscan.geometry.rgb_grid import RGBGridPredictor, UPSTREAM_CHECKPOINT_SHA256


MANIFEST_SHA256 = "35bfb05f9380d9c796aeb6ab61713ccf3a218e848e3d276b3729f93937b2e927"
SELECTION_SHA256 = "995584cfea8a98c6bdc50c54a7edaaa42acb87a2c17618b6a4206dffca16cf57"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_checkpoint(directory):
    """Recompute one global selection from the fixed development intervals."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "steps": 2000,
        "eval_every": 500,
        "batch_size": 4,
        "seed": 20261115,
        "manifest_sha256": MANIFEST_SHA256,
        "selection_sha256": SELECTION_SHA256,
        "initial_checkpoint_sha256": UPSTREAM_CHECKPOINT_SHA256,
        "scoring": "fixed native chart; no label-dependent orientation selection",
        "source_sha256": sha256(Path(__file__).with_name("fine_tune.py")),
        "data_source_sha256": sha256(Path(__file__).with_name("data.py")),
    }
    if config.get("mode") not in {"head", "full"} or any(
        config.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Fine-tuning experiment configuration/source/data mismatch")
    reports = []
    for step in range(0, 2001, 500):
        report = json.loads(
            (directory / f"development-{step:05d}" / "report.json").read_text()
        )
        if report["step"] != step or len(report["per_sample"]) != 64:
            raise ValueError("Missing fixed-interval development observations")
        reports.append(report)
    winner = min(reports, key=lambda row: row["selection_mean_capture_median_px"])
    selection = {
        "step": winner["step"],
        "score": winner["selection_mean_capture_median_px"],
    }
    if selection != json.loads((directory / "best-step.json").read_text()):
        raise ValueError(
            "Recorded checkpoint selection differs from global development rule"
        )
    path = directory / f"step-{selection['step']:05d}.pt"
    return path, config, selection


class FineTunedGridPredictor(RGBGridPredictor):
    """Use the unchanged RGB/coordinate path with verified experimental weights."""

    def __init__(
        self, directory, *, upstream="artifacts/models/uvdoc.pkl", device="cuda"
    ):
        path, config, selection = selected_checkpoint(directory)
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path)
        if unsafe:
            raise ValueError(f"Unexpected checkpoint globals: {unsafe}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["config"] != config or payload["step"] != selection["step"]:
            raise ValueError("Checkpoint contents disagree with the experiment receipt")
        super().__init__(upstream, device=device)
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.eval()
        self.checkpoint_sha256 = sha256(path)
        self.backend = f"additional-training-uvdoc-v3-{config['mode']}"
        self.receipt = {
            "checkpoint": str(path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "config_sha256": sha256(Path(directory) / "config.json"),
            "selection": selection,
            "unsafe_globals": unsafe,
            "weights_only": True,
            "initial_checkpoint_sha256": UPSTREAM_CHECKPOINT_SHA256,
            "manifest_sha256": MANIFEST_SHA256,
            "selection_sha256": SELECTION_SHA256,
        }
