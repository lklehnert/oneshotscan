import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.whitespace_scanner import WhitespaceGeometryScanner


def test_blank_page_keeps_all_four_edges_without_a_background_border():
    photo = np.full((180, 240, 3), 0.15, dtype=np.float32)
    photo[20:160, 20:220] = 0.9
    scanner = WhitespaceGeometryScanner(analysis_edge=128, maximum_output_edge=256)
    result = scanner.scan(photo)
    grid = result["grid"]["xy"]
    np.testing.assert_allclose(
        grid[[0, 0, -1, -1], [0, -1, -1, 0]],
        [[20, 20], [219, 20], [219, 159], [20, 159]],
        atol=1e-5,
    )
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    assert result["diagnostics"]["corridor_count"] == 0
    assert restoration.result.image.min() >= 0.89
    assert scanner.receipt["learned_parameters"] == 0


def test_scanner_runs_with_ml_runtime_imports_blocked():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'onnxruntime', 'transformers'}:
        raise RuntimeError('An ML runtime was requested')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.whitespace_scanner import WhitespaceGeometryScanner
photo = np.full((180, 240, 3), 0.15, dtype=np.float32)
photo[20:160, 20:220] = 0.9
scanner = WhitespaceGeometryScanner(analysis_edge=128, maximum_output_edge=128)
result = scanner.scan(photo)
assert result['diagnostics']['uses_learned_weights'] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "options", [{"analysis_edge": 32}, {"use_paths": 1}, {"maximum_output_edge": 10}]
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        WhitespaceGeometryScanner(**options)
