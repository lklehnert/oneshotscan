import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_frozen_ocr_cache.py"
SPEC = importlib.util.spec_from_file_location("frozen_ocr_cache_paths", SCRIPT)
ADAPTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ADAPTER)


def numerical_cache(tmp_path, monkeypatch, count=50):
    freeze = tmp_path / "freeze.json"
    freeze.write_text("numerical hash fixture; no model or training input")
    cache = tmp_path / "heldout-detection-int8"
    cache.mkdir()

    for index in range(count):
        (cache / f"{index:05d}.npz").write_bytes(f"numerical bytes {index}".encode())

    monkeypatch.setattr(ADAPTER, "verify_benchmark_freeze", lambda *args: {})
    return freeze, cache


def test_aliases_preserve_every_cache_byte_and_are_idempotent(tmp_path, monkeypatch):
    freeze, cache = numerical_cache(tmp_path, monkeypatch)
    first = ADAPTER.prepare(freeze)
    second = ADAPTER.prepare(freeze)

    assert first == second
    assert len(first["aliases"]) == 50
    assert not first["inference_or_metric_code_changed"]

    for original in cache.glob("*.npz"):
        alias = cache / "predictions" / original.name

        assert alias.samefile(original)
        assert alias.read_bytes() == original.read_bytes()


def test_different_existing_alias_is_never_overwritten(tmp_path, monkeypatch):
    freeze, cache = numerical_cache(tmp_path, monkeypatch)
    aliases = cache / "predictions"
    aliases.mkdir()
    corrupted = aliases / "00000.npz"
    corrupted.write_bytes(b"different numerical result")
    original = (cache / "00000.npz").read_bytes()

    with pytest.raises(ValueError, match="alias differs"):
        ADAPTER.prepare(freeze)

    assert corrupted.read_bytes() == b"different numerical result"
    assert (cache / "00000.npz").read_bytes() == original


def test_incomplete_cache_is_rejected_before_alias_directory(tmp_path, monkeypatch):
    freeze, cache = numerical_cache(tmp_path, monkeypatch, count=49)

    with pytest.raises(ValueError, match="exactly fifty"):
        ADAPTER.prepare(freeze)

    assert not (cache / "predictions").exists()


def test_changed_existing_receipt_is_preserved_and_rejected(tmp_path, monkeypatch):
    freeze, _ = numerical_cache(tmp_path, monkeypatch)
    ADAPTER.prepare(freeze)
    receipt = tmp_path / "ocr-cache-alias-verification.json"
    changed = json.loads(receipt.read_text())
    changed["freeze_sha256"] = "changed"
    receipt.write_text(json.dumps(changed))

    with pytest.raises(ValueError, match="receipt differs"):
        ADAPTER.prepare(freeze)

    assert json.loads(receipt.read_text()) == changed
