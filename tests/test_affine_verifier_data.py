"""Geometry is used only for supported, provenance-tracked training targets."""

import numpy as np
import pytest

from oneshotscan.data.affine_verifier_data import (
    selected_training_indices,
    training_affine_errors,
)
from oneshotscan.geometry.repeated_motifs import MotifMatch, PrintedMotif


def fixture_geometry(*, reflected=False, second_scale=1.0, outside=False):
    y, x = np.meshgrid(np.linspace(20, 100, 9), np.linspace(20, 140, 7), indexing="ij")
    reference = np.stack((x, y), axis=-1)

    if reflected:
        reference = reference[:, ::-1].copy()

    points = [[50.0, 50.0], [1000.0, 1000.0] if outside else [100.0, 70.0]]
    motifs = []

    for point, scale in zip(points, (1.0, second_scale)):
        transform = np.diag([scale, scale, 1.0])
        transform[:2, 2] = np.asarray(point) - 23.5 * scale
        motifs.append(
            PrintedMotif(
                np.asarray(point),
                transform,
                np.zeros((48, 48), dtype=np.float32),
                np.zeros(5),
                0,
            )
        )

    match = MotifMatch(0, 1, np.eye(3), np.eye(3), 0.99, 0.01, 1, 0.02)
    return motifs, [match], reference


@pytest.mark.parametrize("reflected", [False, True])
def test_true_affine_relation_has_zero_target_with_either_global_orientation(reflected):
    motifs, matches, reference = fixture_geometry(reflected=reflected)
    error, supported = training_affine_errors(motifs, matches, reference)
    np.testing.assert_array_equal(supported, [True])
    np.testing.assert_allclose(error, [0], atol=1e-7)


def test_same_normalized_glyph_with_wrong_physical_scale_is_an_outlier_label():
    motifs, matches, reference = fixture_geometry(second_scale=2)
    error, supported = training_affine_errors(motifs, matches, reference)
    assert supported[0]
    assert error[0] == pytest.approx(1.0)


def test_unsupported_component_is_recorded_without_a_fabricated_good_label():
    motifs, matches, reference = fixture_geometry(outside=True)
    error, supported = training_affine_errors(motifs, matches, reference)
    assert not supported[0]
    assert np.isnan(error[0])


def test_degenerate_training_geometry_is_unsupported():
    motifs, matches, reference = fixture_geometry()
    reference[..., 1] = 40
    error, supported = training_affine_errors(motifs, matches, reference)
    assert not supported[0]
    assert np.isnan(error[0])


def training_entries():
    return [
        {"id": f"{source}-{index}", "source_dataset": source, "split": "train"}
        for source in ("uvdoc-raw", "doc3d")
        for index in range(6)
    ]


def test_capacity_selection_is_balanced_and_keeps_capture_identity_explicit():
    entries = training_entries()
    selected = selected_training_indices(entries, fixed_eight=True)
    assert len(selected) == len(set(selected)) == 8
    assert sum(entries[index]["source_dataset"] == "doc3d" for index in selected) == 4
    assert (
        sum(entries[index]["source_dataset"] == "uvdoc-raw" for index in selected) == 4
    )


def test_parallel_shards_are_disjoint_and_cover_the_full_training_manifest():
    entries = training_entries()
    first = selected_training_indices(entries, start=0, stop=5)
    second = selected_training_indices(entries, start=5)
    assert not set(first) & set(second)
    assert first + second == list(range(len(entries)))


def test_development_entries_are_rejected_before_selection():
    entries = training_entries()
    entries[0]["split"] = "validation"

    with pytest.raises(ValueError, match="training captures only"):
        selected_training_indices(entries)


@pytest.mark.parametrize("start,stop", [(-1, 5), (0, 99), (5, 4), (0, 0)])
def test_invalid_training_ranges_are_rejected(start, stop):
    with pytest.raises(ValueError, match="range"):
        selected_training_indices(training_entries(), start=start, stop=stop)
