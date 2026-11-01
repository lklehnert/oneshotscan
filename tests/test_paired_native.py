"""Paired comparisons retain complete lattices, identities and penalties."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.evaluation.geometry_recovery import (
    ERROR_LENGTHS,
    GeometryEvaluationJournal,
)
from oneshotscan.evaluation.paired_native import (
    PROTOCOL_KEYS,
    SUMMARY_KEYS,
    compare_native_trials,
    digest,
    load_complete_trial,
    paired_change,
)
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    distribution,
    rejected_errors,
)


def make_trial(output, value):
    identifiers = [f"capture-{position:03d}" for position in range(126)]
    protocol = {
        "schema": "oneshotscan-rgb-scanner-native-evaluation-v1",
        "manifest_sha256": "a" * 64,
        "input_contract": ["ordinary unmarked RGB photograph"],
        "ground_truth_in_scanner_inputs": False,
        "camera_intrinsics_supplied": False,
        "manual_page_dimensions_supplied": False,
        "composition_frame": "native-capture",
        "isotropic_augmentation": True,
        "metric_grid_hw": list(METRIC_HW),
        "source_metric_frame": "actual input-photo pixels",
        "normalized_metric_frame": "input x and y each scaled to a 320-pixel extent",
        "selected_ids": identifiers,
        "complete_validation_split": True,
        "exact_capture_recovery": True,
        "illumination_applied_before_geometry_scoring": False,
        "method": {"synthetic_test_value": value},
    }
    assert set(PROTOCOL_KEYS) <= set(protocol)
    journal = GeometryEvaluationJournal(output, protocol)
    pooled = {name: [] for name in ERROR_LENGTHS}
    records = []

    for position, identifier in enumerate(identifiers):
        record = {
            "id": identifier,
            "input_hw": [1920, 1080],
            "composition": {"synthetic_test_position": position},
            "status": "rejected" if position == 125 else "ok",
        }
        identity = {
            "id": identifier,
            "image_sha256": digest(identifier.encode()),
            "annotation_xy_sha256": "b" * 64,
            "annotation_xyz_sha256": "c" * 64,
            "composition": record["composition"],
        }
        errors = {
            name: np.full(length, value, dtype=float)
            for name, length in ERROR_LENGTHS.items()
        }

        if record["status"] == "rejected":
            errors = rejected_errors(np.zeros((1920, 1080, 1), dtype=np.uint8))
            record["reason"] = "Synthetic rejection fixture"
        else:
            record["source_pixel_replay_exact"] = True

            for name, values in errors.items():
                key = SUMMARY_KEYS[name].removesuffix("_all_captures")
                record[key] = distribution(values)

        journal.save(position, identity, record, errors)
        records.append(record)

        for name, values in errors.items():
            pooled[name].append(values)

    report = {
        "protocol": protocol,
        "captures": 126,
        "accepted": 125,
        "rejected": 1,
        "per_sample": records,
        **{
            SUMMARY_KEYS[name]: distribution(np.concatenate(values))
            for name, values in pooled.items()
        },
    }
    path = output / "report.json"
    path.write_text(json.dumps(report))
    return path


@pytest.fixture(scope="module")
def complete_trials(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired-native-fixtures")
    return make_trial(root / "control", 1.5), make_trial(root / "treatment", 0.75)


@pytest.fixture
def mutable_trial(tmp_path, complete_trials):
    output = tmp_path / "changed"
    shutil.copytree(complete_trials[1].parent, output)
    return output / "report.json"


def rewrite_json(path, mutate):
    value = json.loads(path.read_text())
    mutate(value)
    path.write_text(json.dumps(value))


def rewrite_capture(report_path, mutate, position=0):
    path = report_path.parent / "capture-errors" / f"{position:05d}.npz"

    with np.load(path, allow_pickle=False) as payload:
        arrays = {name: payload[name].copy() for name in ERROR_LENGTHS}
        envelope = json.loads(str(payload["envelope"].item()))

    mutate(envelope, arrays)
    np.savez_compressed(path, envelope=np.array(json.dumps(envelope)), **arrays)


def test_complete_pair_recomputes_every_original_point_and_penalty(complete_trials):
    result = compare_native_trials(*complete_trials)
    changes = result["pooled_changes"]["dense_source"]
    expected_points = 126 * int(np.prod(METRIC_HW))
    assert changes["points"] == expected_points
    assert result["status_transitions"] == {"ok->ok": 125, "rejected->rejected": 1}
    assert changes["control"]["median"] == 1.5
    assert changes["treatment"]["median"] == 0.75
    assert changes["treatment_minus_control"]["median"] == -0.75
    assert changes["unchanged_fraction"] == pytest.approx(1 / 126)
    assert result["native_source_target"]["control"]["achieved"] is False
    assert result["native_source_target"]["treatment"]["achieved"] is True
    assert result["per_capture"][-1]["errors"]["dense_source"]["control"][
        "median"
    ] == pytest.approx(np.hypot(1920, 1080))
    assert len(result["evidence"]["control"]["capture_cache_sha256"]) == 126


def test_signed_delta_is_not_difference_of_quantiles():
    result = paired_change(np.array([1.0, 100.0, 4.0]), np.array([2.0, 3.0, 5.0]))
    assert result["treatment_minus_control"]["median"] == 1.0
    assert result["treatment"]["median"] - result["control"]["median"] == -1.0
    assert result["treatment_minus_control"]["minimum"] == -97.0
    assert result["worsened_fraction"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "field,value",
    [
        ("captures", 125),
        ("accepted", 126),
        ("rejected", 0),
    ],
)
def test_complete_counts_cannot_be_relaxed(mutable_trial, field, value):
    rewrite_json(mutable_trial, lambda report: report.update({field: value}))

    with pytest.raises(ValueError):
        load_complete_trial(mutable_trial)


@pytest.mark.parametrize(
    "field,value",
    [
        ("complete_validation_split", False),
        ("exact_capture_recovery", False),
        ("metric_grid_hw", [89, 61]),
        ("camera_intrinsics_supplied", True),
        ("manual_page_dimensions_supplied", True),
        ("ground_truth_in_scanner_inputs", True),
        ("composition_frame", "prepared640"),
        ("input_contract", ["RGB and known page dimensions"]),
    ],
)
def test_nonqualifying_protocol_is_refused(mutable_trial, field, value):
    rewrite_json(
        mutable_trial,
        lambda report: report["protocol"].update({field: value}),
    )

    with pytest.raises(ValueError, match="complete native RGB-only"):
        load_complete_trial(mutable_trial)


def test_missing_capture_is_not_silently_skipped(mutable_trial):
    (mutable_trial.parent / "capture-errors" / "00125.npz").unlink()

    with pytest.raises(FileNotFoundError):
        load_complete_trial(mutable_trial)


def test_per_capture_error_length_is_mandatory(mutable_trial):
    rewrite_capture(
        mutable_trial,
        lambda envelope, arrays: arrays.update(dense_source=np.ones(12)),
    )

    with pytest.raises(ValueError, match="fixed-lattice"):
        load_complete_trial(mutable_trial)


def test_changed_input_hash_is_not_a_matched_pair(mutable_trial, complete_trials):
    rewrite_capture(
        mutable_trial,
        lambda envelope, arrays: envelope["identity"].update(image_sha256="d" * 64),
    )

    with pytest.raises(ValueError, match="different input pixels"):
        compare_native_trials(complete_trials[0], mutable_trial)


@pytest.mark.parametrize("field", ["annotation_xy_sha256", "annotation_xyz_sha256"])
def test_changed_scoring_labels_are_not_a_matched_pair(
    mutable_trial, complete_trials, field
):
    rewrite_capture(
        mutable_trial,
        lambda envelope, arrays: envelope["identity"].update({field: "d" * 64}),
    )

    with pytest.raises(ValueError, match="different input pixels or scoring labels"):
        compare_native_trials(complete_trials[0], mutable_trial)


def test_rejection_penalties_cannot_be_zeroed(mutable_trial):
    rewrite_capture(
        mutable_trial,
        lambda envelope, arrays: arrays["dense_source"].fill(0),
        position=125,
    )

    with pytest.raises(ValueError, match="penalties were changed"):
        load_complete_trial(mutable_trial)


def test_pooled_quantiles_must_agree_with_original_arrays(mutable_trial):
    rewrite_json(
        mutable_trial,
        lambda report: report["map_error_source_px_all_captures"].update(median=0),
    )

    with pytest.raises(ValueError, match="pooled capture errors"):
        load_complete_trial(mutable_trial)


def test_duplicate_ids_are_refused(mutable_trial):
    rewrite_json(
        mutable_trial,
        lambda report: report["protocol"]["selected_ids"].__setitem__(0, "capture-001"),
    )

    with pytest.raises(ValueError, match="complete native RGB-only"):
        load_complete_trial(mutable_trial)


def test_changed_record_cannot_bypass_cache_integrity(mutable_trial):
    rewrite_json(
        mutable_trial,
        lambda report: report["per_sample"][0].update(source_pixel_replay_exact=False),
    )

    with pytest.raises(ValueError, match="differs from the report"):
        load_complete_trial(mutable_trial)
