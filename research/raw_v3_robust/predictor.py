"""Tensor-safe adapter for the single globally selected robustness checkpoint."""

import json
from pathlib import Path

import numpy as np
import torch

from oneshotscan.geometry.rgb_grid import RGBGridPredictor, UPSTREAM_CHECKPOINT_SHA256
from research.raw_v3_learning.predictor import MANIFEST_SHA256, SELECTION_SHA256, sha256
from research.raw_v3_robust.train import source_hashes


def selected_checkpoint(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "experiment": "perspective-teacher-v1",
        "steps": 2000,
        "eval_every": 500,
        "batch_size": 4,
        "seed": 20261115,
        "learning_rate": 5e-6,
        "teacher_weight": 0.25,
        "weight_decay": 1e-4,
        "initial_checkpoint_sha256": UPSTREAM_CHECKPOINT_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
        "selection_sha256": SELECTION_SHA256,
        "source_hashes": source_hashes(),
        "scoring": "fixed native chart; no label-dependent orientation selection",
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Robustness experiment source/config/data mismatch")

    observations = []
    ids = None
    for step in range(0, 2001, 500):
        report = json.loads(
            (directory / f"development-{step:05d}" / "report.json").read_text()
        )
        captures = report["per_sample"]
        current_ids = [capture["id"] for capture in captures]
        if report["step"] != step or len(captures) != 64 or len(set(current_ids)) != 64:
            raise ValueError("Incomplete fixed-interval development observations")

        if ids is not None and current_ids != ids:
            raise ValueError("Development identities/order changed")

        ids = current_ids
        score = float(np.mean([capture["median_px"] for capture in captures]))
        if not np.isfinite(score) or not np.isclose(
            score, report["selection_mean_capture_median_px"], rtol=0, atol=1e-10
        ):
            raise ValueError("Invalid or inconsistent global selection score")

        observations.append({"step": step, "score": score})

    winner = min(observations, key=lambda item: item["score"])
    recorded = json.loads((directory / "best-step.json").read_text())
    if winner["step"] != recorded["step"] or not np.isclose(
        winner["score"], recorded["score"], rtol=0, atol=1e-10
    ):
        raise ValueError("Recorded selection disagrees with the global rule")

    return directory / f"step-{winner['step']:05d}.pt", config, recorded


class RobustGridPredictor(RGBGridPredictor):
    def __init__(self, directory, *, device="cuda"):
        path, config, selection = selected_checkpoint(directory)
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path)
        if unsafe:
            raise ValueError(f"Unexpected checkpoint globals: {unsafe}")

        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["config"] != config or payload["step"] != selection["step"]:
            raise ValueError("Checkpoint and experiment receipt disagree")

        super().__init__("artifacts/models/uvdoc.pkl", device=device)
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.model.eval()
        self.checkpoint_sha256 = sha256(path)
        self.backend = "perspective-teacher-research-v3"
        self.receipt = {
            "checkpoint": str(path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "config_sha256": sha256(Path(directory) / "config.json"),
            "selection": selection,
            "unsafe_globals": unsafe,
            "weights_only": True,
            "initial_checkpoint_sha256": UPSTREAM_CHECKPOINT_SHA256,
            "manifest_sha256": MANIFEST_SHA256,
        }
