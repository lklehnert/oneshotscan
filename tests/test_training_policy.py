import copy

import pytest

from oneshotscan.data import training_policy as implementation


def payload():
    return {
        "samples": [
            {
                "id": "doc-good",
                "split": "train",
                "source_dataset": "doc3d",
                "black_background_fraction": 0.0,
            },
            {
                "id": "doc-borderline",
                "split": "train",
                "source_dataset": "doc3d",
                "black_background_fraction": 0.5,
            },
            {
                "id": "uv-train",
                "split": "train",
                "source_dataset": "uvdoc-raw",
            },
            {
                "id": "uv-validation",
                "split": "validation",
                "source_dataset": "uvdoc-raw",
            },
        ]
    }


def test_audit_preserves_inputs_and_exposes_every_policy_exclusion():
    source = payload()
    original = copy.deepcopy(source)
    audit = implementation.audit_training_backgrounds(source)
    assert source == original
    assert audit["compliant"] is False
    assert audit["eligible_capture_ids"] == ["doc-good", "uv-train"]
    assert audit["eligible_counts_by_source"] == {"doc3d": 1, "uvdoc-raw": 1}
    assert [entry["id"] for entry in audit["blocked_captures"]] == ["doc-borderline"]
    assert audit["blocked_captures"][0]["black_background_fraction"] == 0.5
    assert "uv-validation" not in audit["selected_capture_ids"]
    assert audit["manifest_mutated"] is False
    assert audit["split_assignments_changed"] is False


@pytest.mark.parametrize(
    "fraction", [0.5, 0.5221043124858885, 0.5405703991949955, 0.6267860997194042, 1.0]
)
def test_predominantly_black_values_are_rejected_without_threshold_relaxation(fraction):
    source = payload()
    source["samples"][0]["black_background_fraction"] = fraction
    audit = implementation.audit_training_backgrounds(source, ["doc-good"])
    assert not audit["compliant"]
    assert audit["eligible_capture_ids"] == []
    assert audit["blocked_captures"][0]["black_background_fraction"] == fraction


@pytest.mark.parametrize(
    "fraction", [None, True, "0", -0.1, 1.1, float("nan"), float("inf")]
)
def test_missing_or_malformed_metadata_fails_closed(fraction):
    source = payload()
    source["samples"][0]["black_background_fraction"] = fraction
    audit = implementation.audit_training_backgrounds(source, ["doc-good"])
    assert not audit["compliant"]
    assert audit["blocked_captures"][0]["black_background_fraction"] is None
    assert "malformed" in audit["blocked_captures"][0]["reason"]


@pytest.mark.parametrize(
    "identifiers", [[], "doc-good", ["absent"], ["doc-good", "doc-good"], [1]]
)
def test_selected_capture_identity_is_strict(identifiers):
    with pytest.raises(ValueError, match="malformed"):
        implementation.audit_training_backgrounds(payload(), identifiers)


def test_validation_capture_and_other_source_cannot_become_training_inputs():
    source = payload()

    with pytest.raises(ValueError, match="training captures"):
        implementation.audit_training_backgrounds(source, ["uv-validation"])

    source["samples"][0]["source_dataset"] = "other"

    with pytest.raises(ValueError, match="training captures"):
        implementation.audit_training_backgrounds(source, ["doc-good"])


def test_shared_manifest_validation_runs_before_background_filtering(monkeypatch):
    calls = []

    def reject_leakage(path):
        calls.append(path)
        raise ValueError("capture overlap from shared validator")

    monkeypatch.setattr(implementation, "load_rgb_manifest", reject_leakage)

    with pytest.raises(ValueError, match="capture overlap"):
        implementation.require_training_backgrounds("manifest.json", ["doc-good"])

    assert calls == ["manifest.json"]


def test_required_policy_returns_audit_or_rejects_blocked_ids(monkeypatch):
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload())
    audit = implementation.require_training_backgrounds(
        "manifest.json", ["doc-good", "uv-train"]
    )
    assert audit["compliant"]

    with pytest.raises(ValueError, match="doc-borderline"):
        implementation.require_training_backgrounds("manifest.json", ["doc-borderline"])
