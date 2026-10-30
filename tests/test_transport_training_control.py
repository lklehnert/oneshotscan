import json

import pytest

pytest.importorskip("torch")

from oneshotscan.evaluation import transport_training_control as control


def corpus(tmp_path, monkeypatch):
    samples = []

    for source in ("doc3d", "uvdoc-raw"):
        for index in range(7):
            path = tmp_path / f"{source}-{index}.npz"
            path.write_bytes(b"selection fixture; not loaded as geometry")
            samples.append(
                {
                    "id": path.stem,
                    "path": path.name,
                    "source_dataset": source,
                    "split": "train",
                }
            )

    payload = {
        "samples": samples + [{"id": "held-out", "split": "validation"}],
        "textures": [{"id": "train", "split": "train"}, {"split": "validation"}],
    }
    monkeypatch.setattr(control, "load_rgb_manifest", lambda _: payload)
    manifest = tmp_path / "original.json"
    manifest.write_text("{}")
    return manifest


def test_selected_manifest_preserves_root_paths_and_splits(tmp_path, monkeypatch):
    manifest = corpus(tmp_path, monkeypatch)
    output = tmp_path / "selected.json"
    entries = control.fixed_training_manifest(manifest, output)
    result = json.loads(output.read_text())
    assert len(entries) == 8
    assert sum(entry["source_dataset"] == "doc3d" for entry in entries) == 4
    assert sum(entry["source_dataset"] == "uvdoc-raw" for entry in entries) == 4
    assert all(entry["split"] == "train" for entry in entries)
    assert all((tmp_path / entry["path"]).is_file() for entry in entries)
    assert all(not entry["path"].startswith("/") for entry in entries)
    assert result["textures"] == [{"id": "train", "split": "train"}]
    assert manifest.read_text() == "{}"


def test_manifest_cannot_move_outside_corpus_root(tmp_path, monkeypatch):
    manifest = corpus(tmp_path, monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    with pytest.raises(ValueError, match="original dataset root"):
        control.fixed_training_manifest(manifest, scratch / "selected.json")


def test_existing_selection_is_not_overwritten(tmp_path, monkeypatch):
    manifest = corpus(tmp_path, monkeypatch)
    output = tmp_path / "selected.json"
    output.write_text("preserve")

    with pytest.raises(FileExistsError):
        control.fixed_training_manifest(manifest, output)

    assert output.read_text() == "preserve"


def test_selection_is_reproducible(tmp_path, monkeypatch):
    manifest = corpus(tmp_path, monkeypatch)
    first = control.fixed_training_manifest(manifest, tmp_path / "first.json", seed=17)
    second = control.fixed_training_manifest(
        manifest, tmp_path / "second.json", seed=17
    )
    assert first == second
