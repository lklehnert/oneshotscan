"""Strict checkpoint loading for the two fresh learned geometry mechanisms."""

import hashlib
from pathlib import Path

import torch

from oneshotscan.data.training_state import experiment_identity
from oneshotscan.geometry.distortion_energy import PatchDistortionEnergy
from oneshotscan.geometry.flow_matching import GeometryFlow


def load_new_method(path, *, method, device):
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload.get("metadata", {})

    if (
        payload.get("schema") != "oneshotscan-fresh-geometry-model-v1"
        or metadata.get("method") != method
        or payload.get("identity") != experiment_identity(metadata)
        or payload.get("step") != metadata.get("steps")
    ):
        raise ValueError(
            "Inference requires an identified completed fresh-method checkpoint"
        )

    models = {
        "geometry-flow": (GeometryFlow, "geometry/flow_matching.py"),
        "distortion-energy": (PatchDistortionEnergy, "geometry/distortion_energy.py"),
    }

    if method not in models:
        raise ValueError("Unknown fresh learned geometry method")

    model_class, relative = models[method]
    source = Path(__file__).resolve().parents[1] / relative
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    if digest != metadata.get("source_sha256", {}).get(relative):
        raise ValueError(
            "Inference model implementation differs from frozen training source"
        )

    model = model_class(**metadata["model_config"])
    model.load_state_dict(payload["model"], strict=True)
    model.eval().to(device)
    model.requires_grad_(False)
    receipt = {
        "method": method,
        "identity": payload["identity"],
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_source_sha256": digest,
        "optimizer_steps": payload["step"],
        "input_size": metadata["input_size"],
        "target_grid_hw": metadata["target_grid_hw"],
        "training_captures": metadata["training_captures"],
        "training_sources": metadata.get("training_sources", {}),
        "training_manifest_sha256": metadata.get("manifest_sha256"),
        "training_ids_sha256": experiment_identity(
            {"ids": sorted(metadata.get("training_ids", []))}
        ),
        "initialization": metadata.get("initialization"),
        "checkpoint_selection": metadata.get("checkpoint_selection"),
    }
    return model, receipt
