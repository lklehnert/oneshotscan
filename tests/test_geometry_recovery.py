"""Recovery preserves exact per-point values and rejects changed protocols."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from oneshotscan.evaluation.geometry_recovery import (
    GeometryEvaluationJournal,
    array_fingerprint,
    capture_identity,
)
from oneshotscan.evaluation.photo_geometry import rejected_errors


def fixture_capture():
    image = np.zeros((140, 100, 3), dtype=np.float32)
    xy = np.zeros((7, 5, 2), dtype=np.float64)
    xyz = np.zeros((7, 5, 3), dtype=np.float64)
    identity = capture_identity("fixture", image, xy, xyz, {"frame": "test"})
    record = {"id": "fixture", "status": "rejected"}
    return identity, record, rejected_errors(image)


def test_recovery_round_trip_preserves_original_values_and_dtypes(tmp_path):
    protocol = {"captures": ["fixture"], "frame": "native"}
    output = tmp_path / "evaluation"
    journal = GeometryEvaluationJournal(output, protocol)
    identity, record, errors = fixture_capture()
    errors["dense_source"][0] = 0.123456789012345
    journal.save(0, identity, record, errors)

    resumed = GeometryEvaluationJournal(output, protocol, resume=True)
    recovered_record, recovered_errors = resumed.load(0, identity)
    assert recovered_record == record

    for name, values in errors.items():
        np.testing.assert_array_equal(values, recovered_errors[name])
        assert recovered_errors[name].dtype == values.dtype

    with pytest.raises(FileExistsError, match="overwritten"):
        resumed.save(0, identity, record, errors)


@pytest.mark.parametrize("field", ["model", "source", "selected_ids", "device"])
def test_recovery_rejects_a_changed_protocol(tmp_path, field):
    output = tmp_path / "evaluation"
    protocol = {field: "original"}
    GeometryEvaluationJournal(output, protocol)

    with pytest.raises(ValueError, match="protocol changed"):
        GeometryEvaluationJournal(output, {field: "changed"}, resume=True)


def test_recovery_rejects_changed_pixels_labels_and_ids(tmp_path):
    journal = GeometryEvaluationJournal(tmp_path / "evaluation", {})
    identity, record, errors = fixture_capture()
    journal.save(0, identity, record, errors)

    for field in identity:
        changed = {**identity, field: "changed"}

        with pytest.raises(ValueError, match="identity or protocol changed"):
            journal.load(0, changed)


@pytest.mark.parametrize("defect", ["missing", "wrong-length", "nan", "negative"])
def test_recovery_rejects_incomplete_or_invalid_error_values(tmp_path, defect):
    journal = GeometryEvaluationJournal(tmp_path / "evaluation", {})
    identity, record, errors = fixture_capture()

    if defect == "missing":
        del errors["grid_source"]
    elif defect == "wrong-length":
        errors["dense_source"] = errors["dense_source"][:-1]
    elif defect == "nan":
        errors["dense_source"][0] = np.nan
    else:
        errors["dense_source"][0] = -1

    with pytest.raises(ValueError, match="Recovery"):
        journal.save(0, identity, record, errors)

    assert journal.load(0, identity) is None


def test_recovery_requires_exact_caches_and_an_incomplete_evaluation(tmp_path):
    with pytest.raises(ValueError, match="exact error caches"):
        GeometryEvaluationJournal(tmp_path / "absent", {}, resume=True)

    output = tmp_path / "evaluation"
    journal = GeometryEvaluationJournal(output, {})
    (journal.captures / "00000.npz.tmp").write_bytes(b"interrupted write")
    identity, _, _ = fixture_capture()
    assert journal.load(0, identity) is None
    (output / "report.json").write_text("{}")

    with pytest.raises(FileExistsError, match="complete report"):
        GeometryEvaluationJournal(output, {}, resume=True)


def test_array_fingerprint_includes_dtype_shape_and_pixels():
    array = np.arange(6, dtype=np.float32)
    assert array_fingerprint(array) != array_fingerprint(array.reshape(2, 3))
    assert array_fingerprint(array) != array_fingerprint(array.astype(np.float64))
    assert array_fingerprint(array) != array_fingerprint(array + 1)
    assert array_fingerprint(array) == array_fingerprint(array.copy())


def test_interrupted_evaluator_resumes_without_repeating_committed_inference(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_query_geometry.py"
    specification = importlib.util.spec_from_file_location("recovery_evaluator", script)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    image = np.full((140, 100, 3), 0.8, dtype=np.float32)
    row, column = np.meshgrid(
        np.linspace(10, 130, 7), np.linspace(10, 90, 5), indexing="ij"
    )
    xy = np.stack((column, row), axis=-1)
    xyz = np.stack((column / 100, row / 140, np.zeros_like(row)), axis=-1)
    calls = []
    interrupted = True

    class Pages:
        entries = [{"id": "first"}, {"id": "second"}]
        samples = [{"xyz": xyz}, {"xyz": xyz}]

        def __len__(self):
            return 2

        def composition(self, index):
            return image, np.ones(image.shape[:2]), xy

    class Scanner:
        def __init__(self, *args, **kwargs):
            self.hashes = {"grid": "fixture"}

        def scan(self, photo):
            calls.append(photo)

            if interrupted and len(calls) == 2:
                raise RuntimeError("intentional execution interruption")

            raise ValueError("intentional geometry rejection")

    monkeypatch.setattr(module, "validation_pages", lambda *args: Pages())
    monkeypatch.setattr(module, "GeometryScanner", Scanner)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    output = tmp_path / "evaluation"

    with pytest.raises(RuntimeError, match="intentional execution interruption"):
        module.evaluate(manifest, output, frame="square-stress")

    assert len(json.loads((output / "records.json").read_text())) == 1
    interrupted = False
    calls.clear()
    resumed = module.evaluate(manifest, output, frame="square-stress", resume=True)
    assert len(calls) == 1
    assert resumed["captures"] == resumed["rejected"] == 2
    assert resumed["accepted"] == 0
    assert resumed["protocol"]["complete_validation_split"]
    assert not resumed["all_source_replay_exact"]

    calls.clear()
    clean = module.evaluate(manifest, tmp_path / "clean", frame="square-stress")
    assert len(calls) == 2
    assert clean == resumed
