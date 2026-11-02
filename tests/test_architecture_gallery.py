import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from oneshotscan.evaluation.architecture_gallery import (
    RGB_SCANNER_SCHEMA,
    comparison_table,
    export_architecture_gallery,
)


@pytest.fixture
def specification(tmp_path):
    cases = [
        {"id": "portrait", "description": "Curled portrait page"},
        {"id": "fold", "description": "Deep fold"},
        {"id": "landscape", "description": "Landscape page"},
    ]
    architectures = []

    for architecture in ("query", "spatial"):
        root = tmp_path / architecture
        records = []

        for index, case in enumerate(cases):
            identifier = case["id"]
            height, width = (8, 12) if identifier == "landscape" else (12, 8)
            record = {
                "id": identifier,
                "status": "ok",
                "source_pixel_replay_exact": True,
                "input_hw": [height, width],
                "output_hw": [height, width],
            }

            if architecture == "query" and identifier == "fold":
                record.update(status="rejected", reason="Folded <boundary> | overlap")
            else:
                directory = root / "examples" / identifier
                (directory / "scan").mkdir(parents=True)
                Image.new("RGB", (width, height), (40 * index, 80, 120)).save(
                    directory / "input.png"
                )
                Image.new("RGB", (width, height), (60, 50 * index, 180)).save(
                    directory / "scan/restored.png"
                )

            records.append(record)

        root.mkdir(exist_ok=True)
        report = root / "report.json"
        report.write_text(
            json.dumps(
                {
                    "protocol": {
                        "composition_frame": "native-capture",
                        "ground_truth_in_scanner_inputs": False,
                        "camera_intrinsics_used": False,
                        "illumination_applied": False,
                        "model_sha256": {"grid": architecture},
                    },
                    "per_sample": records,
                }
            )
        )
        architectures.append(
            {"key": architecture, "label": architecture.title(), "report": str(report)}
        )

    architectures.append(
        {"key": "attention", "label": "Cross-attention", "state": "in-progress"}
    )
    return {"cases": cases, "architectures": architectures}


def change_report(specification, architecture, transform):
    path = Path(specification["architectures"][architecture]["report"])
    report = json.loads(path.read_text())
    transform(report)
    path.write_text(json.dumps(report))


def test_native_gallery_transposes_examples_and_models_without_resizing(
    specification, tmp_path
):
    output = tmp_path / "gallery"
    receipt = export_architecture_gallery(specification, output)
    table = comparison_table(receipt, prefix="examples/architecture")
    lines = table.splitlines()
    assert len(lines) == 6
    assert lines[0].startswith("| Architecture | portrait")
    assert lines[2].startswith("| Raw input |")
    assert lines[3].startswith("| Query |")
    assert lines[4].startswith("| Spatial |")
    assert lines[5].count("Native evaluation pending") == 3
    assert "Rejected: Folded &lt;boundary&gt; &#124; overlap" in lines[3]
    assert "query-fold-scan.png" not in table
    assert 'href="examples/architecture/landscape-input.png"' in lines[2]
    assert not receipt["image_resizing_applied"]
    assert not receipt["illumination_applied"]
    assert receipt["inputs"]["landscape"]["hw"] == [8, 12]
    assert len(list(output.glob("*.png"))) == 8

    for details in receipt["inputs"].values():
        assert (output / details["filename"]).read_bytes() == Path(
            details["source"]
        ).read_bytes()

    for row in receipt["architectures"]:
        for case in row["cases"].values():
            if case["status"] == "ok":
                details = case["files"]["scan"]
                copied = output / details["filename"]
                assert copied.read_bytes() == Path(details["source"]).read_bytes()
                assert (
                    hashlib.sha256(copied.read_bytes()).hexdigest() == details["sha256"]
                )

    assert json.loads((output / "gallery.json").read_text()) == receipt
    assert (output / "gallery.md").read_text() == comparison_table(receipt)


def test_gallery_rejects_different_input_pixels_before_creating_output(
    specification, tmp_path
):
    root = Path(specification["architectures"][1]["report"]).parent
    Image.new("RGB", (8, 12), "white").save(root / "examples/portrait/input.png")
    output = tmp_path / "gallery"

    with pytest.raises(ValueError, match="identical input pixels"):
        export_architecture_gallery(specification, output)

    assert not output.exists()


@pytest.mark.parametrize(
    "field, value",
    [
        ("source_pixel_replay_exact", False),
        ("input_hw", [1, 1]),
        ("output_hw", [1, 1]),
        ("status", "unavailable"),
    ],
)
def test_gallery_rejects_unverified_or_inconsistent_scan_records(
    specification, tmp_path, field, value
):
    change_report(
        specification,
        1,
        lambda report: report["per_sample"][0].update({field: value}),
    )

    with pytest.raises(ValueError):
        export_architecture_gallery(specification, tmp_path / "gallery")


@pytest.mark.parametrize(
    "field, value",
    [
        ("composition_frame", "square-stress"),
        ("ground_truth_in_scanner_inputs", True),
        ("camera_intrinsics_used", True),
        ("illumination_applied", True),
    ],
)
def test_gallery_requires_the_native_photo_only_geometry_protocol(
    specification, tmp_path, field, value
):
    change_report(
        specification,
        0,
        lambda report: report["protocol"].update({field: value}),
    )

    with pytest.raises(ValueError, match="native photo-only geometry reports"):
        export_architecture_gallery(specification, tmp_path / "gallery")


def test_gallery_refuses_missing_or_duplicate_capture_records(specification, tmp_path):
    change_report(specification, 0, lambda report: report["per_sample"].pop())

    with pytest.raises(ValueError, match="every comparison capture"):
        export_architecture_gallery(specification, tmp_path / "missing")

    change_report(
        specification,
        1,
        lambda report: report["per_sample"].append(report["per_sample"][0]),
    )
    specification["architectures"].pop(0)

    with pytest.raises(ValueError, match="unique capture IDs"):
        export_architecture_gallery(specification, tmp_path / "duplicate")


def convert_fresh_report(specification, schema, *, schema_less=False):
    path = Path(specification["architectures"][0]["report"])
    report = json.loads(path.read_text())
    report["protocol"] = {
        "schema": schema,
        "composition_frame": "native-capture",
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_supplied": False,
        "illumination_applied_before_geometry_scoring": False,
        "uses_learned_weights": False,
    }

    for index, record in enumerate(report["per_sample"]):
        directory = path.parent / "examples" / record["id"]
        directory.mkdir(parents=True, exist_ok=True)

        if record["status"] == "rejected":
            height, width = record["input_hw"]
            Image.new("RGB", (width, height), (40 * index, 80, 120)).save(
                directory / "input.png"
            )
        else:
            (directory / "scan.png").write_bytes(
                (directory / "scan/restored.png").read_bytes()
            )

        if record["status"] == "ok" and schema == RGB_SCANNER_SCHEMA:
            save_rgb_diagnostics(directory, record)

    if schema_less:
        report["protocol"].pop("schema")
        report["protocol"]["input_contract"] = ["ordinary unmarked RGB photograph"]

    path.write_text(json.dumps(report))
    return path


def save_rgb_diagnostics(directory, record):
    source_roles = (
        "sampled-points",
        "constraint-cue-density",
        "source-sampling-density",
        "predicted-page-mask",
    )

    for role in (*source_roles, "corrected", "illumination"):
        height, width = (
            record["input_hw"] if role in source_roles else record["output_hw"]
        )
        Image.new("RGB", (width, height), (30, 60, 90)).save(
            directory / (role + ".png")
        )

    np.savez_compressed(
        directory / "geometry.npz",
        illumination=np.ones((*record["output_hw"], 3), dtype=np.float32),
    )


@pytest.mark.parametrize(
    "schema",
    [
        "oneshotscan-heuristic-ribbon-native-v1",
        "oneshotscan-fresh-method-native-evaluation-v1",
        RGB_SCANNER_SCHEMA,
    ],
)
def test_gallery_supports_fresh_reports_and_verifies_rejected_inputs(
    specification, tmp_path, schema
):
    convert_fresh_report(specification, schema)
    receipt = export_architecture_gallery(specification, tmp_path / "fresh")
    row = receipt["architectures"][0]
    assert row["cases"]["fold"]["status"] == "rejected"
    assert "input" in row["cases"]["fold"]["files"]
    assert row["cases"]["portrait"]["files"]["scan"]["source"].endswith("scan.png")
    assert comparison_table(receipt).splitlines()[2].startswith("| Raw input |")

    root = Path(specification["architectures"][0]["report"]).parent
    Image.new("RGB", (8, 12), "white").save(root / "examples/fold/input.png")

    with pytest.raises(ValueError, match="identical input pixels"):
        export_architecture_gallery(specification, tmp_path / "different")

    assert not (tmp_path / "different").exists()


@pytest.mark.parametrize(
    "field",
    [
        "ground_truth_in_scanner_inputs",
        "camera_intrinsics_supplied",
        "illumination_applied_before_geometry_scoring",
    ],
)
def test_gallery_keeps_strict_photo_only_checks_for_fresh_schemas(
    specification, tmp_path, field
):
    convert_fresh_report(specification, "oneshotscan-heuristic-ribbon-native-v1")
    change_report(
        specification,
        0,
        lambda report: report["protocol"].update({field: True}),
    )

    with pytest.raises(ValueError, match="native photo-only geometry reports"):
        export_architecture_gallery(specification, tmp_path / "invalid")


@pytest.mark.parametrize("schema_less", [False, True])
def test_rgb_gallery_keeps_native_diagnostics_and_raw_array_references(
    specification, tmp_path, schema_less
):
    report = convert_fresh_report(
        specification, RGB_SCANNER_SCHEMA, schema_less=schema_less
    )
    output = tmp_path / "rgb-gallery"
    receipt = export_architecture_gallery(specification, output)
    row = receipt["architectures"][0]
    expected_roles = {
        "input",
        "scan",
        "corrected",
        "illumination",
        "sampled-points",
        "constraint-cue-density",
        "source-sampling-density",
        "predicted-page-mask",
    }

    for identifier, case in row["cases"].items():
        if case["status"] == "rejected":
            assert set(case["files"]) == {"input"}
            assert "raw_illumination" not in case
            continue

        assert set(case["files"]) == expected_roles

        for details in case["files"].values():
            source = Path(details["source"])
            copied = output / details["filename"]
            assert copied.read_bytes() == source.read_bytes()
            assert hashlib.sha256(copied.read_bytes()).hexdigest() == details["sha256"]

        raw = case["raw_illumination"]
        expected = report.parent / "examples" / identifier / "geometry.npz"
        assert raw["source"] == str(expected)
        assert raw["array"] == "illumination"
        assert raw["sha256"] == hashlib.sha256(expected.read_bytes()).hexdigest()

    assert len(list(output.glob("*.png"))) == 20
    assert not list(output.glob("*.npz"))
    assert receipt["image_bytes"] == sum(
        path.stat().st_size for path in output.glob("*.png")
    )
    assert not receipt["image_resizing_applied"]
    assert comparison_table(receipt).splitlines()[2].startswith("| Raw input |")


@pytest.mark.parametrize(
    "filename, failure",
    [
        ("corrected.png", "wrong-size"),
        ("sampled-points.png", "wrong-size"),
        ("source-sampling-density.png", "missing"),
        ("geometry.npz", "missing"),
    ],
)
def test_rgb_gallery_checks_diagnostics_before_creating_output(
    specification, tmp_path, filename, failure
):
    report = convert_fresh_report(specification, RGB_SCANNER_SCHEMA)
    source = report.parent / "examples" / "portrait" / filename

    if failure == "wrong-size":
        Image.new("RGB", (1, 1), "white").save(source)
    else:
        source.unlink()

    output = tmp_path / "invalid-rgb-gallery"

    with pytest.raises((ValueError, FileNotFoundError)):
        export_architecture_gallery(specification, output)

    assert not output.exists()


@pytest.mark.parametrize(
    "field",
    [
        "ground_truth_in_scanner_inputs",
        "camera_intrinsics_supplied",
        "illumination_applied_before_geometry_scoring",
    ],
)
@pytest.mark.parametrize("schema_less", [False, True])
def test_rgb_gallery_retains_photo_only_protocol_checks(
    specification, tmp_path, field, schema_less
):
    convert_fresh_report(specification, RGB_SCANNER_SCHEMA, schema_less=schema_less)
    change_report(
        specification, 0, lambda report: report["protocol"].update({field: True})
    )

    with pytest.raises(ValueError, match="native photo-only geometry reports"):
        export_architecture_gallery(specification, tmp_path / "invalid-protocol")


@pytest.mark.parametrize("contract", [None, ["RGB photo"], ["RGB", "boundary"]])
def test_schema_less_gallery_requires_the_exact_rgb_only_contract(
    specification, tmp_path, contract
):
    convert_fresh_report(specification, RGB_SCANNER_SCHEMA, schema_less=True)
    change_report(
        specification,
        0,
        lambda report: report["protocol"].update(input_contract=contract),
    )

    with pytest.raises(ValueError, match="native photo-only geometry reports"):
        export_architecture_gallery(specification, tmp_path / "invalid-contract")


def test_gallery_does_not_overwrite_existing_outputs_or_exceed_storage_cap(
    specification, tmp_path
):
    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(FileExistsError, match="fresh output directory"):
        export_architecture_gallery(specification, output)

    with pytest.raises(ValueError, match="storage limit"):
        export_architecture_gallery(specification, tmp_path / "limited", max_bytes=1)

    assert not (tmp_path / "limited").exists()


@pytest.mark.parametrize("change", ["capture-count", "unsafe-id", "row-key", "state"])
def test_gallery_validates_selection_and_pending_state(specification, tmp_path, change):
    changed = copy.deepcopy(specification)

    if change == "capture-count":
        changed["cases"].pop()
    elif change == "unsafe-id":
        changed["cases"][0]["id"] = "../escape"
    elif change == "row-key":
        changed["architectures"][1]["key"] = changed["architectures"][0]["key"]
    else:
        changed["architectures"][-1]["state"] = "completed"

    with pytest.raises(ValueError):
        export_architecture_gallery(changed, tmp_path / "gallery")
