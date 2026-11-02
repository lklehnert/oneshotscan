"""Complete RGB geometry and exact source-pixel replay for mapping connections."""

import inspect

import numpy as np
import pytest
import torch

from oneshotscan.geometry.connection_rgb import (
    ConnectionRGB,
    ConnectionRGBConfig,
    save_connection_rgb,
)
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.connection_scanner import ConnectionScanner


@pytest.fixture(params=["connection", "coordinate-control"])
def scanner(request, tmp_path):
    model = ConnectionRGB(ConnectionRGBConfig(input_edge=128, mode=request.param))
    checkpoint = tmp_path / "model.pt"
    save_connection_rgb(checkpoint, model)
    return ConnectionScanner(checkpoint, maximum_output_edge=128)


def photo():
    return np.random.default_rng(23).random((120, 180, 3), dtype=np.float32)


def test_rgb_is_only_inference_argument_and_native_axes_are_correct(scanner):
    source = photo()
    result = scanner.scan(source)
    grid = result["grid"]["xy"]
    corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    np.testing.assert_allclose(
        corners,
        np.array([[0.15, 0.15], [0.85, 0.15], [0.85, 0.85], [0.15, 0.85]]) * [179, 119],
        atol=2e-5,
    )
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    assert result["diagnostics"]["geometry_annotation_access"] is False
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    assert result["diagnostics"]["orientation_quarter_turns"] == 0
    assert result["aspect"]["width_over_height"] == pytest.approx(1)
    restored = result["restoration"]
    replay = resample(source, restored.backward)
    np.testing.assert_array_equal(replay.image, restored.result.image)
    assert restored.backward.valid.all()
    assert np.isfinite(restored.corrected).all()
    assert np.isfinite(restored.illumination).all()


def test_nonfinite_prediction_is_rejected_without_clamping(scanner, monkeypatch):
    with torch.no_grad():
        output = list(scanner.model(torch.zeros(1, 3, 128, 128)))

    output[0].fill_(float("nan"))
    monkeypatch.setattr(scanner.model, "forward", lambda image: output)

    with pytest.raises(ValueError, match="nonfinite"):
        scanner.scan(photo())


def test_invalid_rgb_is_rejected(scanner):
    with pytest.raises(ValueError, match="RGB"):
        scanner.scan(np.zeros((120, 180), dtype=np.float32))
