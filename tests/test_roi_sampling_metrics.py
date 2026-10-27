import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from oneshotscan.evaluation.roi_sampling import sampling_region_metrics
from oneshotscan.geometry.foreground import isolate_foreground
from oneshotscan.roi.sampling import sample_image_queries


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_realized_queries_follow_the_hot_region_probability_with_jitter():
    mask = np.zeros((80, 60), dtype=bool)
    mask[5:75, 5:55] = True
    region = np.zeros_like(mask)
    region[30:40, 10:50] = True
    scores = mask.astype(np.float32) * 0.01 + region.astype(np.float32)
    queries = sample_image_queries(
        scores, mask, 20000, generator=torch.Generator().manual_seed(919)
    )[0].numpy()
    result = sampling_region_metrics(scores, mask, region, queries)
    count_error = abs(result["observed_query_count"] - result["expected_query_count"])
    assert count_error < 5 * result["binomial_count_standard_deviation"]
    assert result["expected_enrichment_over_uniform"] > 5
    assert result["observed_enrichment_over_uniform"] > 5
    assert result["queries_outside_foreground"] == 0
    assert result["queries"] == 20000


def test_uniform_control_is_not_mistaken_for_fold_enrichment():
    mask = np.ones((40, 40), dtype=bool)
    region = np.zeros_like(mask)
    region[10:20] = True
    scores = mask.astype(np.float32)
    queries = sample_image_queries(
        scores, mask, 16000, generator=torch.Generator().manual_seed(191)
    )[0].numpy()
    result = sampling_region_metrics(scores, mask, region, queries)
    assert result["expected_enrichment_over_uniform"] == pytest.approx(1)
    assert result["observed_enrichment_over_uniform"] == pytest.approx(1, abs=0.06)


def test_empty_reference_region_has_no_invented_enrichment():
    mask = np.ones((8, 8), dtype=bool)
    result = sampling_region_metrics(
        mask.astype(float), mask, ~mask, np.array([[0.3, 0.5]])
    )
    assert result["expected_enrichment_over_uniform"] is None
    assert result["observed_enrichment_over_uniform"] is None
    assert result["observed_query_count"] == 0


@pytest.mark.parametrize("bad_input", ["outside", "zero", "nonfinite", "queries"])
def test_invalid_sampling_evidence_is_rejected(bad_input):
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:7, 1:7] = True
    scores = mask.astype(float)
    queries = np.array([[0.3, 0.5]])

    if bad_input == "outside":
        scores[0, 0] = 0.5
    elif bad_input == "zero":
        scores[3, 3] = 0
    elif bad_input == "nonfinite":
        scores[3, 3] = np.nan
    else:
        queries[0, 0] = 1.1

    with pytest.raises(ValueError, match="valid foreground"):
        sampling_region_metrics(scores, mask, mask, queries)


def test_native_audit_projects_fold_labels_in_the_predicted_foreground_frame():
    module = load_script("audit_native_fold_sampling")
    photo = np.full((100, 120, 3), 0.7, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[10:90, 15:105] = True
    prepared = isolate_foreground(photo, {"mask": mask}, input_size=128)
    rows, columns = np.meshgrid(
        np.linspace(10, 89, 9), np.linspace(15, 104, 7), indexing="ij"
    )
    xy = np.stack((columns, rows), axis=-1)
    x = np.linspace(-1, 1, 7)
    y = np.linspace(-1, 1, 9)
    material_x, material_y = np.meshgrid(x, y)
    flat_xyz = np.stack((material_x, material_y, np.zeros_like(material_x)), -1)
    folded_xyz = np.stack((material_x, material_y, np.abs(material_x)), -1)
    flat_region, support = module.projected_fold_region(xy, flat_xyz, prepared)
    fold_region, folded_support = module.projected_fold_region(xy, folded_xyz, prepared)
    assert not flat_region.any()
    assert fold_region[prepared.mask].any()
    assert not fold_region[~support].any()
    assert support[prepared.mask].mean() > 0.95
    np.testing.assert_array_equal(folded_support, support)


def test_enrichment_summary_retains_the_full_rejection_count_separately():
    module = load_script("audit_native_fold_sampling")
    metrics = {
        "foreground_area_fraction": 0.1,
        "expected_enrichment_over_uniform": 3.0,
        "observed_enrichment_over_uniform": 2.9,
    }
    rows = [
        {"status": "ok", "fold_normal_turn_ge10deg": metrics, "boundary_band": metrics},
        {"status": "rejected", "reason": "intentional test failure"},
    ]
    report = module.enrichment_summary(rows)
    assert report["fold_normal_turn_ge10deg"]["captures_with_region"] == 1
    assert (
        report["fold_normal_turn_ge10deg"]["observed_enrichment_over_uniform_median"]
        == 2.9
    )
    assert sum(row["status"] == "rejected" for row in rows) == 1
