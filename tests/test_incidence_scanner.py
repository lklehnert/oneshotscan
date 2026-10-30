import inspect
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.incidence_scanner import IncidenceGeometryScanner


def test_complete_weight_free_scanner_preserves_source_replay():
    photo = np.full((180, 240, 3), 0.15, dtype=np.float32)
    photo[20:160, 20:220] = 0.92
    cv2.rectangle(photo, (65, 55), (175, 120), (0.1, 0.1, 0.1), 2)
    scanner = IncidenceGeometryScanner(maximum_output_edge=256)
    result = scanner.scan(photo)
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    assert scanner.receipt["training_captures"] == 0
    assert scanner.receipt["uses_font_templates"] is False
    assert result["grid"]["xy"].shape == (89, 61, 2)
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    assert result["diagnostics"]["timing_ms"]["geometry_total"] >= 0


def test_inference_imports_no_ml_runtime():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "tensorflow", "onnxruntime", "transformers"}:
        raise RuntimeError("An ML runtime was requested")

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.incidence_scanner import IncidenceGeometryScanner
photo = np.full((120, 160, 3), 0.15, dtype=np.float32)
photo[15:105, 20:140] = 0.9
scanner = IncidenceGeometryScanner(maximum_output_edge=128)
result = scanner.scan(photo)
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


@pytest.mark.parametrize("options", [{"device": "cuda"}, {"maximum_output_edge": 12}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        IncidenceGeometryScanner(**options)
