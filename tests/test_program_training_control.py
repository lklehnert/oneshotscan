from collections import Counter

import numpy as np
import pytest

from oneshotscan.evaluation.program_training_control import (
    score_programs,
    select_control_indices,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.geometry.address_program import AddressProgramCodec


def training_entries():
    return [
        {"id": f"{dataset}-{index}", "source_dataset": dataset, "split": "train"}
        for dataset in ("doc3d", "uvdoc-raw")
        for index in range(6)
    ]


def test_seeded_selection_uses_the_manifest_raw_uvdoc_identifier():
    entries = training_entries()
    selected = select_control_indices(entries, seed=2519)
    datasets = Counter(entries[index]["source_dataset"] for index in selected)
    assert datasets == {"doc3d": 4, "uvdoc-raw": 4}
    assert len(set(selected)) == 8
    assert selected == select_control_indices(entries, seed=2519)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("split", "validation", "training captures only"),
        ("source_dataset", "uvdoc", "raw UVDoc only"),
        ("id", "doc3d-1", "unique capture IDs"),
    ],
)
def test_selection_rejects_invalid_split_dataset_and_duplicate_ids(
    field, value, message
):
    entries = training_entries()
    entries[0][field] = value

    with pytest.raises(ValueError, match=message):
        select_control_indices(entries, seed=2519)


def test_selection_requires_four_captures_from_each_dataset():
    entries = [entry for entry in training_entries() if entry["id"] != "doc3d-0"]
    entries = [entry for entry in entries if entry["id"] != "doc3d-1"]
    entries = [entry for entry in entries if entry["id"] != "doc3d-2"]

    with pytest.raises(ValueError, match="four training captures per dataset"):
        select_control_indices(entries, seed=2519)


def test_training_program_score_preserves_the_prepared_pixel_frame():
    codec = AddressProgramCodec((3, 3))
    lattice = unit_lattice((3, 3))
    grid = np.array([100, 80]) + lattice * [400, 480]
    tokens = codec.encode(grid, 400 / 480, (640, 640))
    expected = np.array([100, 80]) + unit_lattice((177, 121)) * [400, 480]
    result = score_programs(
        np.stack([tokens]), {"target_xy_dense": expected[None]}, codec, (640, 640)
    )
    assert result["mapping_error_prepared_px"]["p95"] < 0.01
    assert result["per_capture"][0]["supported_fraction"] == 1


def test_collapsed_program_cells_keep_unsupported_point_penalties():
    codec = AddressProgramCodec((3, 3))
    tokens = codec.encode(np.full((3, 3, 2), 200.0), 1, (640, 640))
    expected = unit_lattice((177, 121)) * 639
    result = score_programs(
        np.stack([tokens]), {"target_xy_dense": expected[None]}, codec, (640, 640)
    )
    assert result["mapping_error_prepared_px"]["p95"] == np.hypot(640, 640)
