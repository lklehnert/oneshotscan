"""Training selection must not leak shapes or document source families."""

import hashlib

import pytest

from scripts.fetch_raw_v3_training import select_samples, texture_family


def metadata_fixture():
    families = {"train": [], "development": []}
    for number in range(6, 60):
        family = f"{number:02d}"
        residue = int(hashlib.sha256(family.encode()).hexdigest(), 16) % 5
        families["development" if residue == 0 else "train"].append(family)
    metadata = {}
    for split, session in (("train", "00"), ("development", "08")):
        for capture in range(5):
            for flip in range(2):
                identifier = f"{len(metadata):05d}"
                family = families[split][capture]
                metadata[identifier] = {
                    "sample_id": identifier,
                    "geom_name": f"{session}_{capture:05d}_1_0_{flip}",
                    "texture_name": f"{family}-01.png",
                }
    return metadata, families


def test_selection_is_deterministic_and_shape_family_disjoint():
    metadata, _ = metadata_fixture()
    first = select_samples(metadata, set(), train_count=4, dev_count=4)
    assert first == select_samples(metadata, set(), train_count=4, dev_count=4)
    train = [x for x in first if x["split"] == "train"]
    dev = [x for x in first if x["split"] == "development"]
    assert len({x["capture_id"] for x in first}) == 8
    assert not {x["texture_family"] for x in train} & {x["texture_family"] for x in dev}


def test_generated_excluded_and_locked_data_cannot_fill_a_subset():
    metadata, families = metadata_fixture()
    with pytest.raises(ValueError, match="eligible"):
        select_samples(metadata, set(families["train"]), train_count=1, dev_count=1)
    for item in metadata.values():
        item["geom_name"] = "12_00000_1_0_0"
    with pytest.raises(ValueError, match="eligible"):
        select_samples(metadata, set(), train_count=1, dev_count=1)
    assert texture_family("IF_deepfloyd_catalog/food_1_413.png") is None
    assert texture_family("../06-01.png") is None
    assert texture_family("06-01.png") == "06"


def test_malformed_sample_or_camera_rejects():
    metadata, _ = metadata_fixture()
    metadata["00000"]["sample_id"] = "different"
    with pytest.raises(ValueError, match="identifier"):
        select_samples(metadata, set(), train_count=1, dev_count=1)
    metadata["00000"]["sample_id"] = "00000"
    metadata["00000"]["geom_name"] = "00_00000_2_0_0"
    with pytest.raises(ValueError, match="naming"):
        select_samples(metadata, set(), train_count=1, dev_count=1)
