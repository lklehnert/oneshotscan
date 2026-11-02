"""Ordinary-photo scanner contract, complete-page support and pixel replay."""

import inspect

import numpy as np
import pytest
import torch
from torch import nn

from oneshotscan.geometry.source_graph import SourceGraphConfig
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.source_graph_scanner import SourceGraphScanner


class AnalyticModel(nn.Module):
    """A test-only exact affine chart; no annotation enters scanner.scan."""

    def __init__(self, *, unsupported=False):
        super().__init__()
        self.config = SourceGraphConfig(
            image_edge=64,
            region_size=8,
            channels=16,
            blocks=1,
            patch_size=2,
            context_grid=2,
        )
        self.unsupported = unsupported

    def forward(self, image, points, attributes, neighbors, node_mask):
        uv = (points - points.new_tensor([0.2, 0.2])) / 0.6

        if self.unsupported:
            uv = uv * 0.01 + 0.5

        return {
            "uv": uv,
            "foreground_logits": torch.zeros_like(points[..., 0]),
            "log_aspect": points.new_tensor([np.log(4 / 3)]),
        }


def install_model(monkeypatch, tmp_path, *, unsupported=False):
    import oneshotscan.pipeline.source_graph_scanner as implementation

    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"test model binding")
    model = AnalyticModel(unsupported=unsupported)
    monkeypatch.setattr(
        implementation, "load_model", lambda *args, **kwargs: (model, {"step": 1})
    )
    return SourceGraphScanner(checkpoint, maximum_output_edge=256)


def photo():
    image = np.full((120, 160, 3), 0.2, dtype=np.float32)
    image[24:96, 32:128] = 0.9
    image[45:48, 50:100] = 0.1
    return image


def test_scanner_uses_only_rgb_and_replays_original_source_pixels(
    monkeypatch, tmp_path
):
    scanner = install_model(monkeypatch, tmp_path)
    image = photo()
    original = image.copy()
    result = scanner.scan(image)
    backward = result["restoration"].backward
    replay = resample_bilinear_tiled(image, backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    np.testing.assert_array_equal(image, original)
    assert result["grid"]["xy"].shape == (177, 121, 2)
    assert result["aspect"]["width_over_height"] == pytest.approx(4 / 3)
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    assert result["diagnostics"]["source_nodes"] == len(
        result["geometry_parameters"]["source_region_points"]
    )
    assert result["diagnostics"]["source_nodes"] >= 4
    assert result["diagnostics"]["foreground_head_filters_geometry"] is False
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    expected = np.array([[31.5, 23.5], [127.5, 95.5]])
    actual = result["grid"]["xy"][[0, -1], [0, -1]]
    np.testing.assert_allclose(actual, expected, atol=2e-5)
    assert set(result["geometry_parameters"]) == {
        "source_region_points",
        "source_region_faces",
        "source_region_predicted_uv",
        "source_region_foreground_probability",
    }


def test_incomplete_page_is_rejected_without_padding_or_cropping(monkeypatch, tmp_path):
    scanner = install_model(monkeypatch, tmp_path, unsupported=True)

    with pytest.raises(ValueError, match="complete page"):
        scanner.scan(photo())


def test_invalid_output_limits_fail_before_checkpoint_access(tmp_path):
    with pytest.raises(ValueError, match="maximum scan edge"):
        SourceGraphScanner(tmp_path / "missing.pt", maximum_output_edge=64)
