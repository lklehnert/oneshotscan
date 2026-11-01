"""Complete source-pixel rendering and a genuinely weight-free import path."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.chromatic_quadric_scanner import ChromaticQuadricScanner


def flat_photo():
    photo = np.full((180, 260, 3), 0.12, dtype=np.float32)
    photo[20:160, 25:235] = 0.85
    return photo


def test_no_color_control_scans_complete_rgb_page_with_exact_replay():
    photo = flat_photo()
    result = ChromaticQuadricScanner(use_color=False, maximum_output_edge=256).scan(
        photo
    )
    replay = resample(photo, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    assert result["boundary"]["mask"][90, 130]
    assert not result["diagnostics"]["color"]["enabled"]
    assert np.all(result["geometry_parameters"]["source_height_mesh"] == 0)
    assert result["aspect"]["width_over_height"] == pytest.approx(1.5, rel=0.04)


def test_rank_deficient_color_is_rejected_without_silent_control_fallback():
    with pytest.raises(ValueError, match="rank deficient"):
        ChromaticQuadricScanner(maximum_output_edge=256).scan(flat_photo())


def test_no_ml_runtime_is_imported_by_complete_control_pipeline():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "tensorflow", "onnxruntime", "transformers"}:
        raise RuntimeError("An ML runtime was requested")

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.chromatic_quadric_scanner import ChromaticQuadricScanner
photo = np.full((180, 260, 3), 0.12, dtype=np.float32)
photo[20:160, 25:235] = 0.85
scanner = ChromaticQuadricScanner(use_color=False, maximum_output_edge=256)
result = scanner.scan(photo)
assert scanner.model_hashes == {}
assert result["diagnostics"]["uses_learned_weights"] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr


def test_invalid_grid_rejected_before_reading_a_photo():
    with pytest.raises(ValueError, match="two integer dimensions"):
        ChromaticQuadricScanner(grid_hw=(2, 25))
