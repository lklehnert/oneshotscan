"""Training can use a frozen RGB-predicted foreground without annotation inputs."""

from types import SimpleNamespace

import pytest
import torch

import oneshotscan.data.foreground as foreground_module
from oneshotscan.geometry.forward_training import train_forward


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_boundary_model_is_frozen_and_uses_requested_device(
    monkeypatch, device
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    boundary = torch.nn.Linear(3, 3)
    boundary.train()
    pages = SimpleNamespace()
    monkeypatch.setattr(foreground_module, "RGBPages", lambda *args, **kwargs: pages)
    monkeypatch.setattr(
        foreground_module,
        "load_boundary_checkpoint",
        lambda path: (boundary, {}),
    )
    dataset = foreground_module.ForegroundPages(
        "unused-manifest",
        "train",
        boundary_checkpoint="frozen-boundary.pt",
        boundary_device=device,
    )

    assert dataset.pages is pages
    assert dataset.boundary is boundary
    assert dataset.fixed is None
    assert not boundary.training
    assert all(not parameter.requires_grad for parameter in boundary.parameters())
    assert all(parameter.device.type == device for parameter in boundary.parameters())


def test_invalid_training_boundary_is_rejected_before_cuda_or_output_access(
    tmp_path, monkeypatch
):
    output = tmp_path / "invalid"

    def unexpected_cuda_probe():
        raise AssertionError("Training-mode validation must precede GPU access")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda_probe)

    with pytest.raises(ValueError, match="Training boundary"):
        train_forward(
            "unused-manifest",
            "unused-boundary",
            output,
            training_boundary="unknown",
        )

    assert not output.exists()


def test_invalid_boundary_device_is_rejected_before_dataset_access(monkeypatch):
    def unexpected_dataset(*args, **kwargs):
        raise AssertionError("Device validation must precede dataset access")

    monkeypatch.setattr(foreground_module, "RGBPages", unexpected_dataset)

    with pytest.raises(ValueError, match="CPU or CUDA"):
        foreground_module.ForegroundPages(
            "unused-manifest", "train", boundary_device="meta"
        )
