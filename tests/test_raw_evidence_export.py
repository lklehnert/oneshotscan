"""An interrupted evidence copy is resumable; a completed archive is protected."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def exporter(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "raw_export_test", scripts / "export_raw_v2_evidence.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resume_keeps_identical_bytes_and_repairs_partial_copy(tmp_path, exporter):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(b"complete archived source")
    exporter.copy_evidence(source, destination)
    os.utime(destination, ns=(1_000_000_000, 1_000_000_000))
    exporter.copy_evidence(source, destination)
    assert destination.stat().st_mtime_ns == 1_000_000_000
    destination.write_bytes(b"partial")
    exporter.copy_evidence(source, destination)
    assert destination.read_bytes() == source.read_bytes()


def test_resume_refuses_a_completed_manifest(tmp_path, exporter):
    data, examples = tmp_path / "data", tmp_path / "examples"
    data.mkdir()
    examples.mkdir()
    (data / "manifest.json").write_text("[]")
    args = SimpleNamespace(
        data_output=data, examples_output=examples, resume_incomplete=True
    )
    with pytest.raises(ValueError, match="no final manifest"):
        exporter.main(args)


def test_default_export_refuses_existing_directories(tmp_path, exporter):
    args = SimpleNamespace(
        data_output=tmp_path, examples_output=tmp_path / "new", resume_incomplete=False
    )
    with pytest.raises(FileExistsError, match="fresh"):
        exporter.main(args)
