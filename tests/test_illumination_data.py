import importlib.util
import json
from pathlib import Path

import pytest

from oneshotscan.data.io import write_json


SOURCE = Path(__file__).resolve().parents[1] / "scripts/prepare_illumination_data.py"
SPEC = importlib.util.spec_from_file_location("illumination_data_preparer", SOURCE)
preparer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparer)


def indexed(name):
    return {
        "name": name,
        "bytes": 100,
        "compressed_bytes": 80,
        "crc32": 123,
        "header_offset": 0,
    }


def test_whole_texture_families_are_disjoint_and_benchmark_sources_are_excluded():
    names = [
        "UVDoc_raw/textures/04-01.png",
        "UVDoc_raw/textures/05-02.png",
        "UVDoc_raw/textures/01_stagedancing_p0027.png",
        "UVDoc_raw/textures/libregraphicsmag_1_2-08.png",
        "another-dataset/textures/06-01.png",
        *[
            f"UVDoc_raw/textures/{family:02d}-{page:02d}.png"
            for family in (6, 7, 10)
            for page in range(5)
        ],
    ]
    first = preparer.texture_selection({"members": [indexed(name) for name in names]})
    second = preparer.texture_selection(
        {"members": [indexed(name) for name in reversed(names)]}
    )

    assert first == second and len(first) == 9
    assert {item["family"] for item in first if item["split"] == "train"} == {
        "06",
        "07",
    }
    assert {item["family"] for item in first if item["split"] == "validation"} == {"10"}
    assert all(item["name"].startswith("UVDoc_raw/textures/") for item in first)

    with pytest.raises(ValueError, match="No eligible"):
        preparer.texture_selection({"members": [indexed(names[0])]})


def test_protocol_rejects_other_sources_before_loading_data(tmp_path):
    write_json(
        tmp_path / "protocol.json",
        {"schema": preparer.SCHEMA, "training_sources": ["another-dataset"]},
    )

    with pytest.raises(ValueError, match="UVDoc-only"):
        preparer.load_protocol(tmp_path)

    write_json(
        tmp_path / "protocol.json",
        {
            "schema": preparer.SCHEMA,
            "training_sources": ["uvdoc-raw"],
            "textures": [indexed("UVDoc_raw/textures/04-01.png")],
        },
    )

    with pytest.raises(ValueError, match="Unexpected texture"):
        preparer.load_protocol(tmp_path)


def test_real_metadata_plan_is_small_and_has_disjoint_source_families():
    project = SOURCE.parents[1]
    path = project / "artifacts/quality-diagnosis/uvdoc-archive-index.json"

    if not path.is_file():
        pytest.skip("Public metadata index is not installed")

    selection = preparer.texture_selection(json.loads(path.read_text()))
    train = {item["family"] for item in selection if item["split"] == "train"}
    validation = {item["family"] for item in selection if item["split"] == "validation"}

    assert not train & validation
    assert len(selection) == 159
    assert sum(item["compressed_bytes"] for item in selection) < 180 * 1024**2
