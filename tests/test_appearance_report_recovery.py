"""Cache-only report recovery retains all captures, errors and frozen identities."""

import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.data.io import write_json
from oneshotscan.evaluation import appearance_report_recovery as recovery
from oneshotscan.evaluation.geometry_recovery import (
    ERROR_LENGTHS,
    GeometryEvaluationJournal,
    capture_identity,
)
from oneshotscan.evaluation.geometry_regions import add_mapping_regions
from oneshotscan.evaluation.photo_geometry import (
    ASPECT_REJECTION_ERROR,
    METRIC_HW,
    distribution,
    rejected_errors,
    score_geometry,
)
from oneshotscan.evaluation.rgb_scanner import (
    EXAMPLE_IDS,
    save_rgb_example,
    sha256,
    summarize_rgb_captures,
)
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


@pytest.fixture
def complete_journal(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"synthetic_fixture": true}')
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"checkpoint identity fixture; never deserialized")
    frozen = tmp_path / "frozen"
    package = Path(recovery.__file__).resolve().parents[1]
    sources = {}

    for relative in recovery.SCORING_SOURCES:
        path = frozen / "src/oneshotscan" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package / relative, path)
        sources[relative] = sha256(path)

    identifiers = [*EXAMPLE_IDS, *(f"fixture-{i:03d}" for i in range(3, 126))]
    entries = [{"id": identifier} for identifier in identifiers]
    v, u = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 9), indexing="ij")
    xy = np.stack((8 + 46 * u, 6 + 34 * v), -1)
    xyz = np.stack((1.5 * u, v, np.zeros_like(u)), -1)
    photo = np.full((48, 64, 3), 0.85, dtype=np.float32)
    mask = np.ones(photo.shape[:2], dtype=bool)
    result = render_geometry_prediction(
        photo,
        xy,
        1.5,
        diagnostics={"timing_ms": {"geometry": 2.5}},
        maximum_output_edge=128,
    )
    measured, _ = score_geometry(result, photo, mask, xy, xyz)
    accepted_errors = {
        name: np.full(size, 0.25) for name, size in ERROR_LENGTHS.items()
    }
    accepted_errors["dense_source"][:2] = 80.0

    for name, field in recovery.ERROR_RECORD_FIELDS.items():
        measured[field] = distribution(accepted_errors[name])

    class FixturePages:
        def __init__(self, path, split):
            assert Path(path) == manifest
            assert split == "validation"
            self.entries = copy.deepcopy(entries)
            self.samples = [{"xyz": xyz.copy()} for _ in entries]

    def compose(pages, position, root, *, isotropic_augmentation):
        assert isotropic_augmentation
        image = photo.copy()
        image[0, 0, 0] = position / 200
        composition = {"fixture_id": entries[position]["id"], "frame": "native-capture"}
        return image, mask.copy(), xy.copy(), composition

    monkeypatch.setattr(recovery, "RGBPages", FixturePages)
    monkeypatch.setattr(recovery, "native_validation_composition", compose)
    protocol = {
        "schema": "oneshotscan-rgb-scanner-native-evaluation-v1",
        "manifest_sha256": sha256(manifest),
        "model_sha256": {"appearance_map": sha256(checkpoint)},
        "input_contract": ["ordinary unmarked RGB photograph"],
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_supplied": False,
        "manual_page_dimensions_supplied": False,
        "composition_frame": "native-capture",
        "isotropic_augmentation": True,
        "metric_grid_hw": list(METRIC_HW),
        "selected_ids": identifiers,
        "saved_example_ids": list(EXAMPLE_IDS),
        "complete_validation_split": True,
        "method": {"checkpoint": str(checkpoint.resolve())},
        "pipeline_source_sha256": sources,
    }
    output = tmp_path / "evaluation"
    journal = GeometryEvaluationJournal(output, protocol)
    pages = FixturePages(manifest, "validation")
    records = []
    expected = []

    for position, entry in enumerate(entries):
        image, _, annotation, composition = compose(
            pages, position, None, isotropic_augmentation=True
        )
        identity = capture_identity(entry["id"], image, annotation, xyz, composition)

        if position < 113:
            record = {"id": entry["id"], "status": "ok", **copy.deepcopy(measured)}
            errors = accepted_errors
        else:
            record = {
                "id": entry["id"],
                "status": "rejected",
                "relative_aspect_error": ASPECT_REJECTION_ERROR,
            }
            errors = rejected_errors(image)

        add_mapping_regions(record, {}, annotation, xyz, errors)
        journal.save(position, identity, record, errors)
        expected.append(errors["dense_source"])
        records.append(record)

    write_json(output / "records.json", records)

    for identifier in EXAMPLE_IDS:
        save_rgb_example(output / "examples" / identifier, photo, result)

    return (
        {
            "manifest": manifest,
            "native_rgb_root": tmp_path,
            "output": output,
            "frozen_source": frozen,
            "checkpoint": checkpoint,
        },
        records,
        np.concatenate(expected),
    )


def test_complete_recovery_uses_original_arrays_without_inference(
    complete_journal, monkeypatch
):
    arguments, records, expected = complete_journal
    output = arguments["output"]
    before = {
        str(p.relative_to(output)): sha256(p) for p in output.rglob("*") if p.is_file()
    }

    def forbidden_inference(*args, **kwargs):
        raise AssertionError("Recovery must not invoke scanner inference")

    monkeypatch.setattr(
        "oneshotscan.evaluation.rgb_scanner.evaluate_rgb_scanner", forbidden_inference
    )
    report = recovery.recover_appearance_report(**arguments)
    assert report["captures"] == 126
    assert report["accepted"] == 113
    assert report["rejected"] == 13
    assert report["per_sample"] == records
    assert report["map_error_source_px_all_captures"] == distribution(expected)
    assert report["geometry_total_ms_accepted"] == distribution([])
    assert report["geometry_total_timed_captures"] == 0
    assert report["geometry_total_untimed_captures"] == 113
    assert not report["target"]["achieved"]
    assert report["report_recovery"]["capture_identities_recomputed"] == 126
    assert (
        report["report_recovery"]["pooled_error_points"]["dense_source"]
        == expected.size
    )
    assert not report["report_recovery"]["inference_rerun"]
    assert report["all_source_replay_exact"]

    for relative, expected_hash in before.items():
        assert sha256(output / relative) == expected_hash

    assert (output / "report.json").is_file()
    assert not (output / "report-recovery.tmp.json").exists()
    completed_hash = sha256(output / "report.json")

    with pytest.raises(FileExistsError, match="complete report"):
        recovery.recover_appearance_report(**arguments)

    assert sha256(output / "report.json") == completed_hash


@pytest.mark.parametrize(
    "changed", ["checkpoint", "frozen", "record", "cache", "input"]
)
def test_recovery_rejects_changed_evidence(complete_journal, monkeypatch, changed):
    arguments, records, expected = complete_journal
    output = arguments["output"]

    if changed == "checkpoint":
        arguments["checkpoint"].write_bytes(b"different checkpoint")
    elif changed == "frozen":
        path = (
            arguments["frozen_source"] / "src/oneshotscan" / recovery.SCORING_SOURCES[0]
        )
        path.write_text("changed frozen source")
    elif changed == "record":
        records[0]["timing_ms"]["geometry"] += 1
        write_json(output / "records.json", records)
    elif changed == "cache":
        next((output / "capture-errors").glob("*.npz")).unlink()
    else:
        original = recovery.native_validation_composition

        def changed_input(*args, **kwargs):
            image, mask, xy, composition = original(*args, **kwargs)
            image[0, 0, 0] += 0.1
            return image, mask, xy, composition

        monkeypatch.setattr(recovery, "native_validation_composition", changed_input)

    with pytest.raises(ValueError):
        recovery.recover_appearance_report(**arguments)

    assert not (output / "report.json").exists()


def test_missing_total_timings_do_not_change_native_error_quantiles(complete_journal):
    arguments, records, expected = complete_journal
    protocol = json.loads((arguments["output"] / "protocol.json").read_text())
    pooled = {name: expected for name in ERROR_LENGTHS}
    records = [copy.deepcopy(records[0]), copy.deepcopy(records[1])]
    records[1]["timing_ms"]["geometry_total"] = 8.0
    report = summarize_rgb_captures(protocol, records, pooled, {})
    assert report["geometry_total_ms_accepted"] == distribution([8.0])
    assert report["geometry_total_timed_captures"] == 1
    assert report["geometry_total_untimed_captures"] == 1
    assert report["map_error_source_px_all_captures"] == distribution(expected)


def test_changed_error_arrays_and_removed_rejection_penalties_fail():
    errors = {name: np.zeros(size) for name, size in ERROR_LENGTHS.items()}
    record = {"status": "ok"}

    for name, field in recovery.ERROR_RECORD_FIELDS.items():
        record[field] = distribution(errors[name])

    errors["dense_source"][0] = 1.0

    with pytest.raises(ValueError, match="recorded scores"):
        recovery.validate_cached_scores(record, errors, np.zeros((20, 30, 3)))

    with pytest.raises(ValueError, match="full penalties"):
        recovery.validate_cached_scores(
            {"status": "rejected"}, errors, np.zeros((20, 30, 3))
        )
