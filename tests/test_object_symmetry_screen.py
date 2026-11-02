import numpy as np

from oneshotscan.evaluation.object_symmetry_screen import (
    compare_scores,
    displacement_modes,
    summarize,
)


def test_perturbations_preserve_every_boundary_node_in_native_source_units():
    for field in displacement_modes((17, 13)).values():
        np.testing.assert_array_equal(field[[0, -1]], 0)
        np.testing.assert_array_equal(field[:, [0, -1]], 0)
        np.testing.assert_allclose(np.linalg.norm(field, axis=-1).max(), 1)


def test_only_identical_contour_support_is_compared_between_candidates():
    reference = np.arange(6) * 0.01
    support = np.ones(6, dtype=bool)
    changed_support = support.copy()
    changed_support[0] = False
    candidate = reference + 0.1
    candidate[0] = -100
    result = compare_scores(reference, support, candidate, changed_support)
    assert result["common_objects"] == 5
    np.testing.assert_allclose(result["score_delta"], 0.1)
    assert result["correct_map_preferred"]


def test_insufficient_contours_do_not_count_as_an_objective_success():
    values = np.zeros(3)
    support = np.ones(3, dtype=bool)
    result = compare_scores(values, support, values, support)
    assert result["status"] == "insufficient_common_objects"
    records = [{"status": "frontend_failed"}, {"comparisons": []}]
    summary = summarize(records)
    assert summary["2.0"]["correct_preferred_all_fraction"] == 0
    assert summary["2.0"]["expected_comparisons"] == 12
