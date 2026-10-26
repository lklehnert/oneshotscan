"""Auxiliary fold diagnostics retain native units and rejected captures."""

import numpy as np
import pytest

from oneshotscan.evaluation.geometry_regions import (
    add_mapping_regions,
    mapping_region_masks,
    regional_mapping_errors,
    summarize_mapping_regions,
)
from oneshotscan.evaluation.photo_geometry import METRIC_HW, rejected_errors


def geometry(*, folded=True):
    row, column = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    material = np.stack((column, row), axis=-1)
    xy = material * [800, 1200] + [40, 60]
    height = 0.8 * np.abs(column - 0.5) if folded else np.zeros_like(column)
    xyz = np.concatenate((material, height[..., None]), axis=-1)
    return xy, xyz


def test_region_masks_cover_scoring_lattice_and_canonicalize_annotation_origin():
    xy, xyz = geometry()
    masks = mapping_region_masks(xy, xyz)
    turned = mapping_region_masks(np.rot90(xy), np.rot90(xyz))
    rescaled = mapping_region_masks(xy, 100 * xyz + [17, 81, 3])

    for name, mask in masks.items():
        assert mask.shape == (int(np.prod(METRIC_HW)),)
        assert mask.dtype == np.bool_
        np.testing.assert_array_equal(mask, turned[name])
        np.testing.assert_array_equal(mask, rescaled[name])

    np.testing.assert_array_equal(masks["nonfold"], ~masks["fold_normal_turn_ge10deg"])
    np.testing.assert_array_equal(masks["interior"], ~masks["page_margin_5percent"])
    assert masks["fold_normal_turn_ge10deg"].any()
    assert masks["nonfold"].any()
    assert masks["page_margin_5percent"].any()
    assert masks["interior"].any()


def test_planar_geometry_has_no_fold_regions():
    xy, xyz = geometry(folded=False)
    masks = mapping_region_masks(xy, xyz)
    assert not masks["fold_normal_turn_ge10deg"].any()
    assert masks["nonfold"].all()


def test_regional_errors_keep_original_units_and_do_not_modify_primary_arrays():
    xy, xyz = geometry()
    count = int(np.prod(METRIC_HW))
    errors = {
        "dense_source": np.linspace(2, 8, count),
        "dense_normalized": np.linspace(0.25, 1, count),
    }
    original = {name: value.copy() for name, value in errors.items()}
    records, pooled = regional_mapping_errors(xy, xyz, errors)

    for name, mask in mapping_region_masks(xy, xyz).items():
        assert records[name]["points"] == int(mask.sum())
        np.testing.assert_array_equal(
            pooled[name]["source_px"], original["dense_source"][mask]
        )
        np.testing.assert_array_equal(
            pooled[name]["320eq_px"], original["dense_normalized"][mask]
        )
        assert records[name]["source_px"]["p95"] == pytest.approx(
            8 * records[name]["320eq_px"]["p95"]
        )

    for name, expected in original.items():
        np.testing.assert_array_equal(errors[name], expected)


def test_rejected_native_captures_remain_in_every_present_region():
    xy, xyz = geometry()
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    count = int(np.prod(METRIC_HW))
    records = []
    pooled = {}

    for status in ("ok", "rejected"):
        record = {"status": status}
        errors = (
            {"dense_source": np.ones(count), "dense_normalized": np.ones(count) / 6}
            if status == "ok"
            else rejected_errors(image)
        )
        add_mapping_regions(record, pooled, xy, xyz, errors)
        records.append(record)

    summary = summarize_mapping_regions(records, pooled)

    for values in summary["regions"].values():
        assert values["captures_with_region"] == 2
        assert values["rejected_captures_with_region"] == 1
        assert values["source_px"]["p95"] == pytest.approx(np.hypot(1080, 1920))
        assert values["320eq_px"]["p95"] == pytest.approx(np.hypot(320, 320))
        assert values["points"] > 0


def test_regional_scoring_rejects_incompatible_error_arrays():
    xy, xyz = geometry()

    with pytest.raises(ValueError, match="fixed-lattice"):
        regional_mapping_errors(
            xy, xyz, {"dense_source": np.ones(3), "dense_normalized": np.ones(3)}
        )
