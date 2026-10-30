"""Complete RGB-only contract for the weight-free domain scanner."""

import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.domain_scanner import DomainGeometryScanner


def test_scanner_uses_original_pixels_and_returns_complete_geometry():
    photo = np.full((180, 240, 3), 0.16, dtype=np.float32)
    photo[20:160, 30:210] = 0.92
    cv2.line(photo, (60, 65), (180, 65), (0.08, 0.08, 0.08), 2)
    scanner = DomainGeometryScanner(mesh_hw=(25, 19), maximum_output_edge=256)
    result = scanner.scan(photo)
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    assert result["grid"]["xy"].shape == (25, 19, 2)
    assert 0.1 < result["aspect"]["width_over_height"] < 10
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["uses_supplied_geometry"] is False
    assert result["diagnostics"]["internal_content_used"] is False
    assert result["timing_ms"]["geometry_total"] > 0
    assert result["diagnostics"]["timing_ms"] == result["timing_ms"]
    assert scanner.receipt["learned_parameters"] == 0
    assert scanner.model_hashes == {}
    assert restoration.illumination.shape == restoration.result.image.shape
    assert np.isfinite(restoration.illumination).all()


def test_inference_does_not_import_ml_runtimes():
    code = """
import builtins
original_import = builtins.__import__


def checked(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "tensorflow", "onnxruntime", "transformers"}:
        raise RuntimeError("An ML runtime was requested")

    return original_import(name, *args, **kwargs)


builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.domain_scanner import DomainGeometryScanner
photo = np.full((120, 160, 3), 0.16, dtype=np.float32)
photo[15:105, 20:140] = 0.92
result = DomainGeometryScanner(mesh_hw=(17, 13), maximum_output_edge=160).scan(photo)
assert result["diagnostics"]["uses_learned_weights"] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("value", [0, 127, True, 1.5])
def test_invalid_output_limit_is_rejected(value):
    with pytest.raises(ValueError, match="output edge"):
        DomainGeometryScanner(maximum_output_edge=value)
