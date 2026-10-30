"""Prepared-unit scoring, exclusive outputs and safe checkpoint controls."""

import json
from pathlib import Path

import pytest
import torch

from oneshotscan.evaluation.representation_control import (
    MANIFEST_SHA256,
    decode_prediction,
    file_hash,
    fit_program,
    load_data,
    prepared_errors,
    save_checkpoint,
    train,
)
from oneshotscan.geometry.function_transport import material_grid, source_functions


@pytest.fixture
def synthetic_data(tmp_path):
    data = tmp_path / "synthetic-data"
    data.mkdir()
    xy = 0.7 * material_grid((17, 13)).expand(8, -1, -1, -1) + 0.1
    cached = {
        "photo": torch.rand(8, 3, 64, 64),
        "dense_xy": xy,
        "log_aspect": torch.zeros(8),
        "identifiers": [f"synthetic-test-{index}" for index in range(8)],
        "prepared_frame_hw": [640, 640],
        "manifest_sha256": MANIFEST_SHA256,
    }
    torch.save(cached, data / "fixed-batch.pt")
    receipt = {"fixed_batch_sha256": file_hash(data / "fixed-batch.pt")}
    (data / "receipt.json").write_text(json.dumps(receipt))
    return data


def test_normalized_error_is_converted_to_prepared_pixel_units():
    expected = material_grid((7, 5))
    actual = expected.clone()
    actual[:, 0] += 2 / 639
    measured = prepared_errors(actual, expected)
    assert measured["median"] == pytest.approx(1, abs=1e-5)
    assert measured["p95"] == pytest.approx(1, abs=1e-5)


def test_load_data_checks_the_actual_saved_tensor_file(synthetic_data):
    cached, _ = load_data(synthetic_data, "cpu")
    assert len(cached["identifiers"]) == 8

    with (synthetic_data / "fixed-batch.pt").open("ab") as stream:
        stream.write(b"changed")

    with pytest.raises(ValueError, match="identity changed"):
        load_data(synthetic_data, "cpu")


def test_atomic_checkpoint_is_safe_loadable(tmp_path):
    path = tmp_path / "last.pt"
    payload = {"step": 1, "parameters": torch.arange(8), "history": [{"loss": 0.5}]}
    save_checkpoint(path, payload)
    restored = torch.load(path, weights_only=True)
    torch.testing.assert_close(restored["parameters"], payload["parameters"])
    assert not path.with_suffix(".pt.tmp").exists()


def test_operator_decoder_uses_all_function_values():
    xy = material_grid((9, 7)) * 0.6
    values = source_functions(xy)
    actual = decode_prediction({"operator": values}, (9, 7))
    torch.testing.assert_close(actual, xy)


@pytest.mark.parametrize("kind", ["operator", "coordinate", "program"])
def test_training_smoke_and_checkpoint_scope(synthetic_data, tmp_path, kind):
    output = tmp_path / kind
    train(synthetic_data, output, kind=kind, steps=1, device="cpu")
    summary = json.loads((output / "summary.json").read_text())
    assert summary["qualifies_native_target"] is False
    assert summary["final"]["step"] == 1
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["step"] == 1
    assert saved["identity"]["prior_checkpoint_used"] is False

    with pytest.raises(FileExistsError):
        train(synthetic_data, output, kind=kind, steps=1, device="cpu")


def test_program_capacity_smoke_is_explicitly_annotation_assisted(
    synthetic_data, tmp_path
):
    output = tmp_path / "capacity"
    fit_program(synthetic_data, output, steps=1, device="cpu")
    summary = json.loads((output / "summary.json").read_text())
    assert summary["annotation_assisted"] is True
    assert summary["training_only"] is True
    assert summary["qualifies_native_target"] is False
    assert summary["final"]["step"] == 1
