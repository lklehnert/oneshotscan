import numpy as np
import pytest

from oneshotscan.evaluation.joint_candidate_audit import (
    aligned_reference,
    candidate_measurements,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice


def test_candidate_errors_use_native_anisotropic_axes_and_keep_all_nodes():
    candidates = np.array([[[0.1, 0.2], [0.11, 0.2]], [[1.2, 0.5], [1.1, 0.5]]])
    selected = candidates[:, 0]
    expected = np.array([[11, 40], [110, 100]])
    measurements, nearest = candidate_measurements(
        candidates, selected, expected, (201, 101)
    )
    np.testing.assert_allclose(measurements["unary_node_source_px"], [1, 10])
    np.testing.assert_allclose(measurements["joint_node_source_px"], [1, 10])
    np.testing.assert_allclose(
        measurements["annotation_nearest_retained_node_source_px"], [0, 0], atol=1e-12
    )
    np.testing.assert_allclose(nearest, candidates[:, 1])


def test_selected_positions_can_differ_from_top_unary_without_changing_candidates():
    candidates = np.array([[[0.2, 0.3], [0.4, 0.5]], [[0.6, 0.7], [0.8, 0.9]]])
    frozen = candidates.copy()
    expected = candidates[:, 1] * [100, 200]
    measurements, nearest = candidate_measurements(
        candidates, candidates[:, 1], expected, (201, 101)
    )
    np.testing.assert_allclose(measurements["joint_node_source_px"], [0, 0])
    assert np.all(measurements["unary_node_source_px"] > 0)
    np.testing.assert_array_equal(candidates, frozen)
    np.testing.assert_array_equal(nearest, candidates[:, 1])


@pytest.mark.parametrize(
    "candidates, selected, expected, source_hw",
    [
        (np.zeros((2, 0, 2)), np.zeros((2, 2)), np.zeros((2, 2)), (200, 100)),
        (np.zeros((2, 4, 2)), np.zeros((3, 2)), np.zeros((2, 2)), (200, 100)),
        (np.full((2, 4, 2), np.nan), np.zeros((2, 2)), np.zeros((2, 2)), (200, 100)),
        (np.zeros((2, 4, 2)), np.zeros((2, 2)), np.zeros((2, 2)), (1, 100)),
    ],
)
def test_invalid_measurements_fail_explicitly(
    candidates, selected, expected, source_hw
):
    with pytest.raises(ValueError, match="Finite candidate"):
        candidate_measurements(candidates, selected, expected, source_hw)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_annotation_alignment_matches_native_geometry_scorer(turns):
    reference = unit_lattice((9, 7)) * [100, 200] + [20, 30]
    rotated = np.rot90(reference, turns)
    np.testing.assert_array_equal(aligned_reference(rotated), reference)
