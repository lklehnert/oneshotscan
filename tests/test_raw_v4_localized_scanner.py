"""Integration contracts without network access or pretrained model loading."""

from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.geometry.equivariant_grid import uv_lattice
from oneshotscan.pipeline.raw_scan import RawScanner, render_raw
from research.raw_v4_localization.scanner import LocalizedRawScanner
from scripts.scan_raw_localized import main


@pytest.fixture
def scanner(monkeypatch):
    grid = uv_lattice((45, 31)) * [70, 90] + [10, 15]
    predictor = SimpleNamespace(
        checkpoint_sha256="test-geometry-checkpoint",
        predict_frame=lambda photo: {
            "xy": grid.copy(),
            "geometry_diagnostics": {"localization_rescue_used": True},
        },
    )

    def fake_base(self, checkpoint, **options):
        assert options == {
            "device": "cpu",
            "quality": "framed",
            "mask_checkpoint": "mask",
        }
        self.quality = "framed"
        self.refine_boundary = False
        self.predictor = SimpleNamespace(
            predictor=predictor,
            foreground=SimpleNamespace(checkpoint_sha256="test-mask-checkpoint"),
        )

    monkeypatch.setattr(RawScanner, "__init__", fake_base)
    monkeypatch.setattr(
        "research.raw_v4_localization.scanner.LocalizedGridPredictor",
        lambda geometry, foreground: geometry,
    )
    return LocalizedRawScanner("geometry", "mask"), grid


def test_scanner_keeps_exact_original_rgb_render_and_honest_metadata(scanner):
    instance, grid = scanner
    photo = np.random.default_rng(32).random((120, 100, 3), dtype=np.float32)
    result = instance.scan(photo, long_edge=96)
    expected, support = render_raw(photo, grid, result["diagnostics"]["output_hw"])
    np.testing.assert_array_equal(result["image"], expected)
    np.testing.assert_array_equal(result["valid"], support)
    assert not result["diagnostics"]["generated_texture"]
    assert not result["diagnostics"]["illumination_correction"]
    assert not result["diagnostics"]["independent_segmentation_accuracy_known"]
    assert result["diagnostics"]["quality"] == "localized-experimental"
    assert result["diagnostics"]["mask_checkpoint_sha256"] == "test-mask-checkpoint"


def test_experimental_scanner_retains_incompatible_crop_guard(scanner):
    instance, _ = scanner
    with pytest.raises(ValueError, match="Do not combine"):
        instance.scan(np.ones((120, 100, 3), np.float32), crop="auto")


def test_cli_refuses_existing_output_before_model_or_image_loading(tmp_path):
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        main(["nonexistent.jpg", "--output", str(tmp_path)])
