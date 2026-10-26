"""Oracle diagnostics retain native units, support and failure penalties."""

from dataclasses import replace

import numpy as np
import pytest

from oneshotscan.evaluation.native_floor import (
    annotation_map,
    native_field_errors,
    oracle_query_pairs,
    summarize_methods,
)
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    sample_grid,
    unit_lattice,
)


def reference_grid():
    material = unit_lattice((13, 9))
    u, v = material[..., 0], material[..., 1]
    return np.stack(
        (40 + 500 * u + 20 * np.sin(3 * v), 35 + 700 * v + 7 * np.sin(2 * u)),
        axis=-1,
    )


def test_oracle_inverts_reference_bilinear_coordinates_and_marks_outside_queries():
    reference = reference_grid()
    queries = np.random.default_rng(89).uniform(0.01, 0.99, (257, 2))
    source = sample_grid(reference, queries)
    source = np.concatenate((source, [[-100, -100]]))
    recovered, observed = oracle_query_pairs(reference, source)
    assert observed[:-1].all()
    assert not observed[-1]
    np.testing.assert_allclose(recovered[:-1], queries, atol=5e-7)


def test_native_field_errors_match_identity_on_fixed_primary_lattice():
    reference = reference_grid()
    errors = native_field_errors(annotation_map(reference), reference, (900, 640))

    for values in errors.values():
        assert values.shape == (int(np.prod(METRIC_HW)),)
        np.testing.assert_allclose(values, 0, atol=1e-12)


def test_diagnostic_source_errors_scale_while_320_equivalent_values_stay_fixed():
    reference = reference_grid()
    displaced = annotation_map(reference + [3, 4])
    errors = native_field_errors(displaced, reference, (900, 640))
    scaled = native_field_errors(
        annotation_map(6 * displaced.xy), 6 * reference, (5400, 3840)
    )
    np.testing.assert_allclose(errors["dense_source"], 5, atol=1e-11)
    np.testing.assert_allclose(
        scaled["dense_source"], 6 * errors["dense_source"], atol=1e-10
    )
    np.testing.assert_allclose(
        scaled["dense_normalized"], errors["dense_normalized"], atol=1e-10
    )


def test_missing_scoring_support_keeps_source_diagonal_penalties():
    reference = reference_grid()
    backward = annotation_map(reference)
    invalid = replace(backward, valid=np.zeros_like(backward.valid))
    errors = native_field_errors(invalid, reference, (1080, 1920))
    np.testing.assert_array_equal(
        errors["dense_source"],
        np.full(int(np.prod(METRIC_HW)), np.hypot(1080, 1920)),
    )
    np.testing.assert_array_equal(
        errors["dense_normalized"],
        np.full(int(np.prod(METRIC_HW)), np.hypot(320, 320)),
    )


def test_method_summary_preserves_rejected_captures_and_original_units():
    records = [
        {"methods": {"oracle": {"status": "ok"}}},
        {"methods": {"oracle": {"status": "rejected"}}},
    ]
    pooled = {
        "oracle": {
            "dense_source": [1, 1, 2202.907, 2202.907],
            "dense_normalized": [0.1, 0.1, 452.548, 452.548],
        }
    }
    summary = summarize_methods(records, pooled)["oracle"]
    assert summary["captures"] == 2
    assert summary["rejected"] == 1
    assert summary["source_px"]["p95"] == pytest.approx(2202.907)
    assert summary["320eq_px"]["p95"] == pytest.approx(452.548)


@pytest.mark.parametrize("reference", [np.zeros((2, 3, 2)), np.full((3, 3, 2), np.nan)])
def test_invalid_oracle_reference_is_rejected(reference):
    with pytest.raises(ValueError, match="complete reference"):
        annotation_map(reference)


@pytest.mark.parametrize("image_hw", [(0, 900), (np.nan, 900), (900,)])
def test_invalid_native_scoring_frame_is_rejected(image_hw):
    reference = reference_grid()

    with pytest.raises(ValueError, match="source height"):
        native_field_errors(annotation_map(reference), reference, image_hw)
