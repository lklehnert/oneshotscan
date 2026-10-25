import importlib.util
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script():
    sys.path.insert(0, str(SCRIPTS))

    try:
        spec = importlib.util.spec_from_file_location(
            "shadow_regression", SCRIPTS / "evaluate_shadow_regression.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    return module


def test_regression_opt_in_precedes_files_models_and_output_creation(tmp_path):
    module = load_script()
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="regression opt-in"):
        module.evaluate(
            Path("absent"), Path("absent"), Path("absent"), Path("absent"), output
        )

    assert not output.exists()


def test_explicit_method_summary_keeps_geometric_rejections_visible():
    module = load_script()
    metric = {
        "pixels": 10,
        "absolute_error_sum": 3.0,
        "squared_error_sum": 0.3,
        "paper_pixels": 8,
        "paper_absolute_error_sum": 1.0,
        "ink_pixels": 2,
        "ink_absolute_error_sum": 2.0,
    }
    records = [
        {"status": "ok", "methods": {"two_scale": metric}},
        {"status": "geometry_rejected"},
    ]
    result = module.summarize(records, methods=("two_scale",))

    assert result["two_scale"]["accepted_photometric_captures"] == 1
    assert result["two_scale"]["pooled_mae"] == pytest.approx(0.1)
