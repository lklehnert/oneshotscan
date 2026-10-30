import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.stroke_scanner import StrokeGeometryScanner


def test_blank_page_fallback_preserves_edges_and_source_pixel_replay():
    image = np.full((180, 240, 3), 0.15, dtype=np.float32)
    image[20:160, 20:220] = 0.9
    result = StrokeGeometryScanner(maximum_output_edge=256).scan(image)
    grid = result["grid"]["xy"]
    np.testing.assert_allclose(
        grid[[0, 0, -1, -1], [0, -1, -1, 0]],
        [[20, 20], [219, 20], [219, 159], [20, 159]],
    )
    assert (
        result["diagnostics"]["geometry_evidence"] == "contrast-boundary-only fallback"
    )
    replay = resample_bilinear_tiled(image, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert result["restoration"].result.image.min() > 0.89
    assert np.isfinite(result["restoration"].illumination).all()


def test_rgb_stroke_page_reaches_the_actual_width_solver():
    image = np.full((240, 300, 3), 0.15, dtype=np.float32)
    image[20:220, 20:280] = 0.94

    for y in range(60, 200, 40):
        for x in range(50, 260, 40):
            cv2.circle(image, (x, y), 10, (0.05, 0.05, 0.05), 3)

    result = StrokeGeometryScanner(maximum_output_edge=256).scan(image)
    assert result["diagnostics"]["geometry_evidence"] == "opposite-edge-width fit"
    assert result["diagnostics"]["fitted_stroke_count"] > 64
    assert len(result["diagnostics"]["source_cue_xy"]) > 64


def test_non_ml_scanner_imports_and_runs_with_all_ml_runtimes_blocked():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'onnxruntime', 'transformers'}:
        raise RuntimeError('ML runtime imported')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.stroke_scanner import StrokeGeometryScanner
image = np.full((180, 240, 3), 0.15, dtype=np.float32)
image[20:160, 20:220] = 0.9
result = StrokeGeometryScanner(maximum_output_edge=128).scan(image)
assert result['diagnostics']['uses_learned_weights'] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, text=True, capture_output=True
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "options", [{"analysis_edge": 32}, {"use_strokes": 1}, {"maximum_output_edge": 20}]
)
def test_bad_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        StrokeGeometryScanner(**options)
