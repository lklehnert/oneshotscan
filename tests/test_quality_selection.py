import numpy as np
import pytest

from oneshotscan.cli import parser
from oneshotscan.markers.train import TrainingConfig, worst_photometric_failure_rate


def summary(recall):
    return {
        "tolerance_px": 3.0,
        "threshold": 0.5,
        "visible_nodes": 7938,
        "visible_recall_at_tolerance": recall,
    }


def test_failure_selection_uses_worse_condition_at_the_fixed_operating_point():
    clean = summary(0.999)
    degraded = summary(0.997)
    clean_before = clean.copy()
    degraded_before = degraded.copy()

    assert worst_photometric_failure_rate(clean, degraded) == pytest.approx(0.003)
    assert worst_photometric_failure_rate(degraded, clean) == pytest.approx(0.003)
    assert clean == clean_before
    assert degraded == degraded_before
    assert worst_photometric_failure_rate(summary(1.0), summary(1.0)) == 0.0
    assert worst_photometric_failure_rate(summary(0.0), summary(1.0)) == 1.0


@pytest.mark.parametrize(
    "change",
    [
        {"tolerance_px": 4.0},
        {"threshold": 0.1},
        {"visible_nodes": 0},
        {"visible_recall_at_tolerance": np.nan},
        {"visible_recall_at_tolerance": np.inf},
        {"visible_recall_at_tolerance": None},
        {"visible_recall_at_tolerance": -0.1},
        {"visible_recall_at_tolerance": 1.1},
    ],
)
def test_failure_selection_rejects_undefined_scores_and_different_regimes(change):
    with pytest.raises(ValueError, match="Failure-rate selection"):
        worst_photometric_failure_rate(summary(1.0), {**summary(1.0), **change})


def test_failure_selection_is_an_explicit_cli_and_training_option():
    metric = "worst_photometric_failure_rate_3px"
    configuration = TrainingConfig(selection_metric=metric)
    arguments = parser().parse_args(
        [
            "train",
            "--manifest",
            "unused.json",
            "--output",
            "unused",
            "--selection-metric",
            metric,
        ]
    )

    assert configuration.selection_metric == metric
    assert arguments.selection_metric == metric
    assert TrainingConfig().selection_metric == "raw_visible_p95_px"
