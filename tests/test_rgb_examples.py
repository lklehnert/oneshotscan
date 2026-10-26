import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]


def exporter_module():
    path = PROJECT / "scripts/export_rgb_examples.py"
    specification = importlib.util.spec_from_file_location("rgb_examples", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def measured_fixture(tmp_path, module):
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    records = []

    for index, identifier in enumerate(module.EXAMPLE_IDS):
        directory = evaluation / "examples" / identifier
        directory.mkdir(parents=True)
        (directory / "intrinsics.json").write_text("[[1,0,0],[0,1,0],[0,0,1]]")
        Image.new("RGB", (9, 7), (40 + index, 60, 80)).save(directory / "input.png")

        for column, relative in enumerate(module.DISPLAY_FILES.values()):
            path = directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (9, 7), (40 + index, 60, 90 + column)).save(path)

        records.append(
            {
                "id": identifier,
                "status": "ok",
                "source_pixel_replay_exact": True,
                "illumination_gain_replay_exact": True,
                "relative_aspect_error": 0.02,
                "map_error_source_px": {"median": 1.0, "p95": 4.0},
            }
        )

    report = {
        "protocol": {
            "schema": "oneshotscan-rgb-five-stage-validation-v1",
            "ground_truth_in_scanner_inputs": False,
            "input_contract": [
                "unmarked RGB photograph",
                "photo-pixel pinhole intrinsics",
            ],
            "model_sha256": {"boundary": "numerical export fixture"},
        },
        "per_sample": records,
    }
    (evaluation / "report.json").write_text(json.dumps(report))
    return evaluation, report


def test_selected_examples_copy_all_four_measured_columns_byte_for_byte(tmp_path):
    module = exporter_module()
    evaluation, _ = measured_fixture(tmp_path, module)
    selected = (module.EXAMPLE_IDS[2], module.EXAMPLE_IDS[0])
    destination = tmp_path / "gallery"
    result = module.export(evaluation, destination, identifiers=selected)

    assert [item["id"] for item in result["examples"]] == list(selected)
    assert not result["mobile_latency_measured"]
    assert "after inference" in result["input_overlay"]
    assert len(list(destination.glob("*.png"))) == 8

    for item in result["examples"]:
        assert set(item["displays"]) == set(module.DISPLAY_FILES)

        for name, display in item["displays"].items():
            target = destination / display["file"]
            source = evaluation / "examples" / item["id"] / module.DISPLAY_FILES[name]
            assert target.read_bytes() == source.read_bytes()
            assert module.sha256(target) == display["sha256"]
            assert display["size_wh"] == [9, 7]

    assert json.loads((destination / "provenance.json").read_text()) == result

    with pytest.raises(FileExistsError, match="fresh"):
        module.export(evaluation, destination, identifiers=selected)


def test_historical_default_example_selection_is_preserved(tmp_path):
    module = exporter_module()
    evaluation, _ = measured_fixture(tmp_path, module)
    result = module.export(evaluation, tmp_path / "default-gallery")

    assert tuple(item["id"] for item in result["examples"]) == module.EXAMPLE_IDS


@pytest.mark.parametrize(
    "identifiers",
    [
        (),
        "08_00000_1",
        ("../outside",),
        ("",),
        ("unknown",),
        ("08_00000_1", "08_00000_1"),
        (None,),
    ],
)
def test_invalid_example_selection_fails_before_creating_gallery(tmp_path, identifiers):
    module = exporter_module()
    evaluation, _ = measured_fixture(tmp_path, module)
    destination = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="identifiers|requested example"):
        module.export(evaluation, destination, identifiers=identifiers)

    assert not destination.exists()


@pytest.mark.parametrize("broken", ["gain", "input-contract", "image"])
def test_unmeasured_or_unreplayable_outputs_are_not_published(tmp_path, broken):
    module = exporter_module()
    evaluation, report = measured_fixture(tmp_path, module)
    identifier = module.EXAMPLE_IDS[0]

    if broken == "gain":
        report["per_sample"][0]["illumination_gain_replay_exact"] = False
    elif broken == "input-contract":
        report["protocol"]["ground_truth_in_scanner_inputs"] = True
    else:
        path = evaluation / "examples" / identifier / "photometric/illumination.png"
        path.write_bytes(b"not a measured image")

    (evaluation / "report.json").write_text(json.dumps(report))
    destination = tmp_path / "must-not-exist"

    with pytest.raises((ValueError, OSError)):
        module.export(evaluation, destination, identifiers=(identifier,))

    assert not destination.exists()
