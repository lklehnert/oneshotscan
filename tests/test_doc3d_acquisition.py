"""Keep matched Doc3D expansion reproducible, disjoint and storage bounded."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location(
    "doc3d_acquisition", Path(__file__).parents[1] / "scripts/fetch_doc3d_subset.py"
)
acquisition = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acquisition)


def indexes():
    return {
        kind: {str(index): SimpleNamespace(file_size=10) for index in range(20)}
        for kind in acquisition.KINDS
    }


def test_expansion_preserves_the_original_random_order_without_repeated_samples():
    members = indexes()
    original, original_bytes = acquisition.plan_members(members, 6, 827, 240)
    expanded, expanded_bytes = acquisition.plan_members(
        members, 12, 827, 480, start_index=6
    )
    combined, combined_bytes = acquisition.plan_members(members, 18, 827, 720)
    assert original + expanded == combined
    assert not set(original) & set(expanded)
    assert original_bytes + expanded_bytes == combined_bytes == 720


@pytest.mark.parametrize("start", [-1, True, 0.5, 25])
def test_offsets_fail_before_any_download(start):
    with pytest.raises(ValueError):
        acquisition.plan_members(indexes(), 2, 827, 1000, start_index=start)


def test_matched_channels_and_uncompressed_storage_budget_are_mandatory():
    members = indexes()
    del members["uv"]["3"]
    selected, _ = acquisition.plan_members(members, 19, 827, 1000)
    assert "3" not in selected

    with pytest.raises(ValueError, match="Insufficient matched"):
        acquisition.plan_members(members, 20, 827, 1000)

    with pytest.raises(ValueError, match="storage budget"):
        acquisition.plan_members(indexes(), 2, 827, 79)
