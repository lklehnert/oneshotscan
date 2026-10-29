"""Prediction-only numerical diagnostics for the post-reset flow-matching model."""

import numpy as np
import pytest

from oneshotscan.evaluation.flow_sampling_audit import audit_photo, compare_predictions
from oneshotscan.evaluation.photo_geometry import unit_lattice


def test_comparison_measures_native_displacement_and_page_ratio_change():
    grid = unit_lattice((9, 7)) * [100, 140]
    result = compare_predictions((grid, 0.7), (grid + [3, 4], 0.77))
    assert result["map_displacement_source_px"]["median"] == pytest.approx(5.0)
    assert result["map_displacement_source_px"]["p95"] == pytest.approx(5.0)
    assert result["relative_page_ratio_change"] == pytest.approx(0.1)


def test_sampling_audit_uses_only_rgb_predictions_and_keeps_failed_hypotheses():
    class FixtureScanner:
        def __init__(self):
            self.calls = []

        def predict(self, photo, *, steps, seed):
            self.calls.append((photo.shape, steps, seed))

            if seed == 1743:
                raise ValueError("Intentional nonfinite hypothesis fixture")

            grid = unit_lattice((9, 7)) * [100, 140]
            grid += [1 / steps, (seed - 1741) * 0.25]
            return grid, 0.7, {"fixture": True}

    scanner = FixtureScanner()
    photo = np.full((200, 160, 3), 0.8, dtype=np.float32)
    report, arrays = audit_photo(scanner, photo)
    assert len(scanner.calls) == 5
    assert all(shape == photo.shape for shape, _, _ in scanner.calls)
    assert report["uses_geometry_labels"] is False
    assert report["complete_scanner_accuracy_evaluation"] is False
    assert report["solver_reference_steps"] == 128
    assert (
        report["solver_comparison"]["128"]["map_displacement_source_px"]["maximum"] == 0
    )
    assert report["seed_comparison"]["1742"]["map_displacement_source_px"][
        "median"
    ] == pytest.approx(0.25)
    assert len(arrays) == 8
    assert report["failed_predictions"] == {
        "steps-64_seed-1743": "Intentional nonfinite hypothesis fixture"
    }


@pytest.mark.parametrize(
    "steps,seeds",
    [((32, 32), (1741, 1742)), ((0, 64), (1741, 1742)), ((32, 64), (1741,))],
)
def test_invalid_sampling_audit_configuration_is_rejected(steps, seeds):
    with pytest.raises(ValueError, match="distinct solver sizes and seeds"):
        audit_photo(None, np.zeros((32, 32, 3)), solver_steps=steps, seeds=seeds)
