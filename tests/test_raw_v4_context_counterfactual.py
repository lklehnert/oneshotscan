import numpy as np

from research.raw_v4_methods.intrinsic import render_field
from scripts.evaluate_raw_v4_context_counterfactual import (
    change_metrics,
    isolate_intervention,
)


def test_exterior_control_keeps_the_page_and_collar_byte_identical():
    original = np.full((50, 50, 3), 0.8, dtype=np.float32)
    relit = original * 0.6
    paper = np.zeros(original.shape[:2], dtype=bool)
    paper[12:38, 12:38] = True

    on_page, exterior = isolate_intervention(original, relit, paper, guard_px=3)

    np.testing.assert_array_equal(on_page[9:41, 9:41], relit[9:41, 9:41])
    np.testing.assert_array_equal(exterior[9:41, 9:41], original[9:41, 9:41])
    np.testing.assert_array_equal(on_page[:9], original[:9])
    np.testing.assert_array_equal(exterior[:9], relit[:9])


def test_identity_exterior_response_is_scored_without_changed_pixels():
    raw = np.full((20, 20, 3), 0.6, dtype=np.float32)
    support = np.ones(raw.shape[:2], dtype=bool)
    zeros = np.zeros_like(raw)
    baseline = render_field(raw, support, zeros)

    assert change_metrics(baseline, baseline, zeros, support) == {
        "rgb_mae": 0.0,
        "delta_log_mae": 0.0,
        "changed_rgb_mae": None,
        "unchanged_rgb_mae": 0.0,
    }
