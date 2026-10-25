import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_illumination.py"
specification = importlib.util.spec_from_file_location("lighting_evaluation", SCRIPT)
evaluation = importlib.util.module_from_spec(specification)
specification.loader.exec_module(evaluation)


def test_encoded_reference_uses_registered_blank_only_for_scoring():
    blank = np.full((8, 12, 3), 0.6, dtype=np.float32)
    albedo = np.full_like(blank, 0.7)
    albedo[2:4, 3:9] = [0.1, 0.3, 0.6]
    image = albedo * blank
    valid = np.ones((8, 12), bool)
    blank[0, 0] = 1
    blank[0, 1] = 0.02
    valid[0, 2] = False
    reference, available = evaluation.compositing_reference(image, blank, valid)

    np.testing.assert_allclose(reference[2:4, 3:9], 0.97 * albedo[2:4, 3:9], atol=1e-7)
    assert not available[0, :3].any()
    assert available[1:].all()
    np.testing.assert_array_equal(reference[0, 2], 1)


def test_photometric_metrics_keep_pixel_and_capture_denominators_explicit():
    reference = np.full((8, 12, 3), 0.95, dtype=np.float32)
    selected = np.ones((8, 12), bool)
    selected[0] = False
    image = reference - 0.1
    metric = evaluation.pixel_metrics(image, reference, selected)
    record = {"status": "ok", "methods": {key: metric for key in evaluation.METHODS}}
    results = evaluation.summarize([record, {"status": "geometry_rejected"}])

    assert metric["pixels"] == 84
    assert metric["paper_pixels"] == 84
    assert metric["ink_pixels"] == 0

    for result in results.values():
        assert result["accepted_photometric_captures"] == 1
        assert result["pooled_mae"] == pytest.approx(0.1)
        assert result["pooled_rmse"] == pytest.approx(0.1)
        assert result["ink_mae"] is None


def test_consumed_regression_requires_opt_in_before_loading_assets(tmp_path):
    with pytest.raises(ValueError, match="explicit regression"):
        evaluation.evaluate(
            Path("missing"),
            Path("missing"),
            Path("missing"),
            Path("missing"),
            tmp_path / "must-not-exist",
        )

    assert not (tmp_path / "must-not-exist").exists()
