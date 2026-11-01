import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.pipeline.print_lattice_scanner import PrintLatticeScanner


def ordinary_photo():
    photo = np.full((180, 240, 3), 0.12, dtype=np.float32)
    photo[20:160, 30:210] = 0.92
    return photo


@pytest.mark.parametrize("use_phase", [True, False])
def test_complete_scanner_replays_original_pixels_and_records_cue_absence(use_phase):
    scanner = PrintLatticeScanner(use_phase=use_phase, maximum_output_edge=256)
    photo = ordinary_photo()
    result = scanner.scan(photo)
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photo, restoration.backward)

    np.testing.assert_array_equal(replay.image, restoration.result.image)
    np.testing.assert_array_equal(replay.valid, restoration.result.valid)
    assert result["grid"]["xy"].shape == (89, 61, 2)
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["inference_inputs"] == [
        "ordinary unmarked RGB photograph"
    ]
    assert result["diagnostics"]["phase"]["status"] != "applied"
    assert scanner.model_hashes == {}
    assert scanner.receipt["uses_learned_weights"] is False
    assert 1.1 < result["aspect"]["width_over_height"] < 1.5


def test_inference_does_not_import_or_execute_an_ml_runtime():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "tensorflow", "onnxruntime", "transformers"}:
        raise RuntimeError("An ML runtime was requested")

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.print_lattice_scanner import PrintLatticeScanner
photo = np.full((180, 240, 3), 0.12, dtype=np.float32)
photo[20:160, 30:210] = 0.92
result = PrintLatticeScanner(maximum_output_edge=256).scan(photo)
assert result["diagnostics"]["uses_learned_weights"] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_raster_budget_validation_is_explicit():
    with pytest.raises(ValueError, match="at least 128"):
        PrintLatticeScanner(maximum_raster_edge=64)
