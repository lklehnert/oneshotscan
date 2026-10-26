import numpy as np
import pytest
from scipy.spatial import cKDTree

from oneshotscan.markers.quality import (
    score_verified_assignments,
    summarize_verified_assignments,
)


def test_reference_scores_exclude_unverified_nodes_and_count_them_as_misses():
    truth = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
    predicted = np.array([[0.1, 0.0], [10.0, 0.0], [np.nan, np.nan], [20.0, 0.0]])
    assigned = np.array([True, True, False, True])
    verified = np.array([True, False, True, True])
    counts, errors = score_verified_assignments(
        predicted, truth, assigned, verified, cKDTree(truth), np.arange(4)
    )
    summary = summarize_verified_assignments([counts], errors.tolist())

    assert counts["assigned_nodes"] == 2
    assert counts["correct_within_1px"] == 1
    assert counts["wrong_dense_index"] == 1
    assert summary["coverage"] == 0.5
    assert summary["recall_1px"] == 0.25
    assert summary["index_error_rate_among_assigned"] == 0.5
    np.testing.assert_allclose(errors, [0.1, 10.0])


def test_reference_scores_support_dense_grids_and_empty_assignments():
    truth = np.zeros((2, 3, 2))
    assigned = np.zeros((2, 3), dtype=bool)
    counts, errors = score_verified_assignments(
        truth,
        truth,
        assigned,
        ~assigned,
        cKDTree(truth.reshape(-1, 2)),
        np.arange(6).reshape(2, 3),
    )
    summary = summarize_verified_assignments([counts], errors.tolist())

    assert summary["total_nodes"] == 6
    assert summary["assigned_nodes"] == 0
    assert summary["recall_1px"] == 0.0
    assert summary["matched_localization"]["p95_px"] is None

    with pytest.raises(ValueError, match="nominal grid"):
        score_verified_assignments(
            truth,
            truth,
            assigned,
            np.zeros(6),
            cKDTree(truth.reshape(-1, 2)),
            np.arange(6).reshape(2, 3),
        )


def test_pitch_field_samples_stride_centers_and_anisotropic_native_xy_units():
    from oneshotscan.markers.quality import sample_pitch_directions

    field = np.zeros((4, 4, 4), dtype=np.float32)
    field[0] = np.arange(4)[None] + 1
    field[3] = 3
    # Field (1, 2) has native center (5.5, 4.5) for 8x16 pixels.
    markers = np.array([[5.5, 4.5]])
    directions = sample_pitch_directions(
        field, markers, (8, 16), (8, 8), np.array([2, 5]), np.array([2, 4])
    )

    np.testing.assert_allclose(directions, [[[0, 1], [2, 0]]])
    assert sample_pitch_directions(
        field, np.empty((0, 2)), (8, 16), (8, 8), np.array([2, 5]), np.array([2, 4])
    ).shape == (0, 2, 2)

    with pytest.raises(ValueError, match="Dense pitch"):
        sample_pitch_directions(
            field[:2], markers, (8, 16), (8, 8), np.array([2, 5]), np.array([2, 4])
        )
