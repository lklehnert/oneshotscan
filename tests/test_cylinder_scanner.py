import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.cylinder_scanner import CylinderScanner


def test_complete_physical_scanner_replays_original_pixels():
    photo = np.full((180, 240, 3), 0.15, dtype=np.float32)
    photo[20:160, 25:215] = 0.94
    result = CylinderScanner(maximum_evaluations=10, maximum_output_edge=256).scan(
        photo
    )
    replay = resample(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["camera_intrinsics_supplied"] is False
    assert result["diagnostics"]["physical_page_dimensions_supplied"] is False
    assert result["diagnostics"]["selected_surface"]["focal_over_source_long_edge"] > 0
    assert result["grid"]["xy"].shape[-1] == 2


def test_inference_does_not_import_an_ml_runtime():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "tensorflow", "onnxruntime", "transformers"}:
        raise RuntimeError("An ML runtime was requested")

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.cylinder_scanner import CylinderScanner
photo = np.full((120, 160, 3), 0.15, dtype=np.float32)
photo[15:105, 20:140] = 0.9
result = CylinderScanner(maximum_evaluations=5, maximum_output_edge=128).scan(photo)
assert result["diagnostics"]["uses_learned_weights"] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, text=True, capture_output=True
    )
    assert completed.returncode == 0, completed.stderr
