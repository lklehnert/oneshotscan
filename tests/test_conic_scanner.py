import inspect
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from oneshotscan.evaluation.rgb_scanner import save_rgb_example
from oneshotscan.geometry.resample import resample
from oneshotscan.pipeline.conic_scanner import ConicGeometryScanner
import oneshotscan.pipeline.conic_scanner as conic_scanner


def page_photo():
    image = np.full((180, 240, 3), 0.15, dtype=np.float32)
    image[20:160, 20:220] = 0.9
    return image


def test_complete_conic_scanner_accepts_only_rgb_and_replays_original_pixels():
    image = page_photo()
    scanner = ConicGeometryScanner(analysis_edge=256, maximum_output_edge=256)
    result = scanner.scan(image)
    assert list(inspect.signature(scanner.scan).parameters) == ["photo"]
    assert result["grid"]["xy"].shape == (89, 61, 2)
    assert result["diagnostics"]["uses_learned_weights"] is False
    assert result["diagnostics"]["geometry_annotation_access"] is False
    assert result["diagnostics"]["supplied_camera_calibration"] is False
    assert result["diagnostics"]["timing_ms"]["geometry_total"] > 0
    assert scanner.model_hashes == {}
    replay = resample(image, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    assert np.isfinite(result["restoration"].illumination).all()
    assert np.isfinite(result["restoration"].corrected).all()


def test_ring_observations_and_full_chart_are_saved_for_independent_audit(tmp_path):
    image = page_photo()
    cv2.circle(image, (120, 90), 20, (0.1, 0.1, 0.1), 3, cv2.LINE_AA)
    scanner = ConicGeometryScanner(analysis_edge=256, maximum_output_edge=256)
    result = scanner.scan(image)
    assert result["diagnostics"]["conic_fit"]["rings"] >= 1
    output = tmp_path / "example"
    save_rgb_example(output, image, result)

    with np.load(output / "geometry.npz", allow_pickle=False) as saved:
        assert saved["conic_forward_chart"].shape == (13, 11, 2)
        assert saved["conic_inverse_chart"].shape == (89, 61, 2)
        assert len(saved["conic_observation_covariances"]) >= 1
        assert len(saved["conic_observation_scores"]) == len(
            saved["conic_observation_covariances"]
        )
        np.testing.assert_array_equal(saved["grid"], result["grid"]["xy"])
        np.testing.assert_array_equal(
            saved["illumination"], result["restoration"].illumination
        )


def test_matched_boundary_control_never_requests_conic_observations(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("The boundary-only control requested conic observations")

    monkeypatch.setattr(conic_scanner, "detect_concentric_rings", refused)
    scanner = ConicGeometryScanner(
        analysis_edge=256, maximum_output_edge=256, use_conic_constraints=False
    )
    result = scanner.scan(page_photo())
    assert result["diagnostics"]["conic_fit"]["rings"] == 0
    assert scanner.receipt["conic_constraints_enabled"] is False


def test_complete_conic_scanner_imports_no_ml_runtime():
    code = """
import builtins
original = builtins.__import__

def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'tensorflow', 'onnxruntime', 'transformers'}:
        raise RuntimeError('An ML runtime was requested')

    return original(name, *args, **kwargs)

builtins.__import__ = checked
import numpy as np
from oneshotscan.pipeline.conic_scanner import ConicGeometryScanner
photo = np.full((120, 160, 3), 0.15, dtype=np.float32)
photo[15:105, 20:140] = 0.9
result = ConicGeometryScanner(analysis_edge=256, maximum_output_edge=128).scan(photo)
assert result['diagnostics']['uses_learned_weights'] is False
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "settings",
    [
        {"analysis_edge": 128},
        {"analysis_edge": 256.0},
        {"maximum_output_edge": 64},
        {"use_conic_constraints": "yes"},
    ],
)
def test_invalid_scanner_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        ConicGeometryScanner(**settings)
