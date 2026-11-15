"""Follow-up selection and byte-accurate original-image interface contracts."""

import json

import numpy as np
import pytest

from research.raw_v3_robust import predictor as robust
from scripts.compare_raw_v3_followup import OriginalBytesResidual


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def development_fixture(tmp_path, monkeypatch, scores):
    monkeypatch.setattr(robust, "source_hashes", lambda: {"fixed-source": "digest"})
    config = {
        "experiment": "perspective-teacher-v1",
        "steps": 2000,
        "eval_every": 500,
        "batch_size": 4,
        "seed": 20261115,
        "learning_rate": 5e-6,
        "teacher_weight": 0.25,
        "weight_decay": 1e-4,
        "initial_checkpoint_sha256": robust.UPSTREAM_CHECKPOINT_SHA256,
        "manifest_sha256": robust.MANIFEST_SHA256,
        "selection_sha256": robust.SELECTION_SHA256,
        "source_hashes": {"fixed-source": "digest"},
        "scoring": "fixed native chart; no label-dependent orientation selection",
    }
    write_json(tmp_path / "config.json", config)
    for step, score in zip(range(0, 2001, 500), scores, strict=True):
        write_json(
            tmp_path / f"development-{step:05d}" / "report.json",
            {
                "step": step,
                "selection_mean_capture_median_px": score,
                "per_sample": [
                    {"id": str(index), "median_px": score} for index in range(64)
                ],
            },
        )

    winner_index = int(np.argmin(scores))
    write_json(
        tmp_path / "best-step.json",
        {
            "step": winner_index * 500,
            "score": scores[winner_index],
        },
    )


def test_global_selection_keeps_untrained_control_and_earliest_ties(
    tmp_path, monkeypatch
):
    development_fixture(tmp_path, monkeypatch, [1, 1, 2, 3, 4])
    path, _, selected = robust.selected_checkpoint(tmp_path)

    assert path.name == "step-00000.pt"
    assert selected == {"step": 0, "score": 1}


def test_global_selection_recomputes_all_capture_scores(tmp_path, monkeypatch):
    development_fixture(tmp_path, monkeypatch, [5, 4, 2, 3, 4])
    path, _, selected = robust.selected_checkpoint(tmp_path)

    assert path.name == "step-01000.pt"
    assert selected["step"] == 1000

    report_path = tmp_path / "development-00500" / "report.json"
    report = json.loads(report_path.read_text())
    report["per_sample"][0]["median_px"] = 0
    write_json(report_path, report)

    with pytest.raises(ValueError, match="selection score"):
        robust.selected_checkpoint(tmp_path)


def test_selection_refuses_missing_interval_and_altered_config(tmp_path, monkeypatch):
    development_fixture(tmp_path, monkeypatch, [5, 4, 2, 3, 4])
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["teacher_weight"] = 0
    write_json(config_path, config)

    with pytest.raises(ValueError, match="mismatch"):
        robust.selected_checkpoint(tmp_path)

    config["teacher_weight"] = 0.25
    write_json(config_path, config)
    (tmp_path / "development-02000" / "report.json").unlink()

    with pytest.raises(FileNotFoundError):
        robust.selected_checkpoint(tmp_path)


def test_selection_refuses_per_capture_identity_changes(tmp_path, monkeypatch):
    development_fixture(tmp_path, monkeypatch, [5, 4, 2, 3, 4])
    report_path = tmp_path / "development-01500" / "report.json"
    report = json.loads(report_path.read_text())
    report["per_sample"][0]["id"] = "different-capture"
    write_json(report_path, report)

    with pytest.raises(ValueError, match="identities"):
        robust.selected_checkpoint(tmp_path)


class ByteRecorder:
    checkpoint_sha256 = "fake-test-only"

    def predict_frame(self, photo):
        self.photo = photo.copy()
        return {"xy": "test-map"}


def test_all_original_byte_values_roundtrip_without_texture_changes():
    source = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=-1)
    decoded = source.astype(np.float32) / 255
    inner = ByteRecorder()
    predictor = OriginalBytesResidual(inner)
    result = predictor.predict_frame(decoded[::-1, ::-1])

    np.testing.assert_array_equal(inner.photo, source[::-1, ::-1])
    assert result == {"xy": "test-map"}
    assert predictor.checkpoint_sha256 == inner.checkpoint_sha256


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan])
def test_residual_bridge_does_not_silently_clip_or_repair_rgb(value):
    photo = np.full((3, 3, 3), value)
    with pytest.raises(ValueError, match="original"):
        OriginalBytesResidual(ByteRecorder()).predict_frame(photo)
