from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.evaluation.fit_gap import (
    fixed_composition,
    map_errors,
    stratified_indices,
    summarize_records,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice


def test_training_selection_is_balanced_deterministic_and_without_replacement():
    entries = [
        {"source_dataset": source}
        for source, count in (("doc3d", 23), ("uvdoc-raw", 7))
        for _ in range(count)
    ]
    selected = stratified_indices(entries, 12)
    assert selected == stratified_indices(entries, 12)
    assert len(set(selected)) == len(selected) == 12
    assert sum(entries[index]["source_dataset"] == "doc3d" for index in selected) == 6
    assert sorted(stratified_indices(entries, 100)) == list(range(30))
    assert stratified_indices([], 4) == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_sampling_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="positive sample limit"):
        stratified_indices([], limit)


def test_fixed_training_composition_preserves_the_training_split_and_rng():
    original = np.random.default_rng(71)
    pages = SimpleNamespace(rng=original, split="train")

    def compose(index, *, isotropic_augmentation):
        assert pages.split == "train"
        assert isotropic_augmentation
        return pages.rng.random(5)

    pages.composition = compose
    first = fixed_composition(pages, 8)
    assert pages.rng is original
    np.testing.assert_array_equal(first, fixed_composition(pages, 8))
    assert pages.rng is original

    def failing_composition(*args, **kwargs):
        raise ValueError("fixture failure")

    pages.composition = failing_composition

    with pytest.raises(ValueError, match="fixture failure"):
        fixed_composition(pages, 8)

    assert pages.rng is original


def test_raw_errors_preserve_actual_source_pixel_scale_and_material_orientation():
    reference = unit_lattice((5, 4)) * [250, 490] + [20, 10]
    predicted = reference + [3, 4]
    errors = map_errors(predicted, reference, (640, 320))
    np.testing.assert_allclose(errors["source_px"], 5, atol=1e-10)
    np.testing.assert_allclose(errors["320eq_px"], np.sqrt(13), atol=1e-10)
    rotated_labels = np.rot90(reference, 1)
    rotated_errors = map_errors(predicted, rotated_labels, (640, 320))
    np.testing.assert_allclose(rotated_errors["source_px"], 5, atol=1e-10)


def test_raw_fold_is_rejected_instead_of_filtering_inconsistent_points():
    reference = unit_lattice((5, 4)) * [250, 490] + [20, 10]
    predicted = reference.copy()
    predicted[2, 2] = predicted[2, 0]

    with pytest.raises(ValueError, match="folds or overlaps"):
        map_errors(predicted, reference, (640, 320))

    predicted[2, 2] = np.nan

    with pytest.raises(ValueError, match="finite source coordinates"):
        map_errors(predicted, reference, (640, 320))


def test_summary_keeps_rejection_penalties_and_separates_sources():
    records = [
        {"source_dataset": "doc3d", "status": "ok"},
        {"source_dataset": "uvdoc-raw", "status": "ok"},
        {"source_dataset": "uvdoc-raw", "status": "rejected"},
    ]
    errors = [
        {"source_px": np.full(20, value), "320eq_px": np.full(20, value / 2)}
        for value in (1, 2, 900)
    ]
    result = summarize_records(records, errors)
    assert result["doc3d"]["source_px"]["p95"] == 1
    assert result["uvdoc-raw"]["captures"] == 2
    assert result["uvdoc-raw"]["rejected"] == 1
    assert result["uvdoc-raw"]["source_px"]["p95"] == 900
    assert result["uvdoc-raw"]["320eq_px"]["p95"] == 450
