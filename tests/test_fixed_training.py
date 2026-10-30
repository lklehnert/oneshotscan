"""Mixed-source training controls preserve paths, splits and material orientation."""

import json

import numpy as np
import pytest

from oneshotscan.data import fixed_training


@pytest.fixture
def manifest_fixture(tmp_path, monkeypatch):
    samples = []

    for dataset in ("doc3d", "uvdoc-raw"):
        for index in range(5):
            samples.append(
                {
                    "id": f"{dataset}-{index}",
                    "source_dataset": dataset,
                    "split": "train",
                    "path": f"{dataset}-{index}.npz",
                }
            )

    samples.append(
        {
            "id": "validation-example",
            "source_dataset": "uvdoc-raw",
            "split": "validation",
            "path": "validation.npz",
        }
    )
    payload = {
        "samples": samples,
        "textures": [
            {"id": "train-texture", "split": "train"},
            {"id": "validation-texture", "split": "validation"},
        ],
    }
    for entry in samples:
        (tmp_path / entry["path"]).touch()

    monkeypatch.setattr(fixed_training, "load_rgb_manifest", lambda _: payload)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    return manifest, payload


def test_selection_keeps_four_per_dataset_and_training_textures(
    manifest_fixture, tmp_path
):
    manifest, _ = manifest_fixture
    destination = tmp_path / "subset.json"
    selected = fixed_training.fixed_training_manifest(manifest, destination, seed=4547)
    assert len(selected) == 8
    assert len({entry["id"] for entry in selected}) == 8
    assert all(entry["split"] == "train" for entry in selected)
    assert sum(entry["source_dataset"] == "doc3d" for entry in selected) == 4
    assert json.loads(destination.read_text())["textures"] == [
        {"id": "train-texture", "split": "train"}
    ]


def test_subset_rejects_paths_outside_the_corpus_root(manifest_fixture, tmp_path):
    manifest, _ = manifest_fixture

    with pytest.raises(ValueError, match="original dataset root"):
        fixed_training.fixed_training_manifest(
            manifest, tmp_path / "outside" / "subset.json"
        )


def test_subset_refuses_overwriting_existing_manifest(manifest_fixture, tmp_path):
    manifest, _ = manifest_fixture
    destination = tmp_path / "subset.json"
    destination.write_text("preserve")

    with pytest.raises(FileExistsError):
        fixed_training.fixed_training_manifest(manifest, destination)

    assert destination.read_text() == "preserve"


def test_subset_rejects_insufficient_source_representation(manifest_fixture, tmp_path):
    manifest, payload = manifest_fixture
    payload["samples"] = [
        entry for entry in payload["samples"] if entry["source_dataset"] != "doc3d"
    ]

    with pytest.raises(ValueError, match="four captures"):
        fixed_training.fixed_training_manifest(manifest, tmp_path / "subset.json")


def test_subset_rejects_train_development_identifier_overlap(
    manifest_fixture, tmp_path
):
    manifest, payload = manifest_fixture
    payload["samples"].extend(
        {**entry, "split": "validation"}
        for entry in list(payload["samples"])
        if entry["split"] == "train"
    )

    with pytest.raises(ValueError, match="identifiers overlap"):
        fixed_training.fixed_training_manifest(manifest, tmp_path / "subset.json")


def test_annotation_target_retains_material_aspect_under_rotation():
    v, u = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 9), indexing="ij")
    xy = np.stack((100 + 200 * u, 70 + 300 * v), axis=-1)
    xyz = np.stack((2 * u, 3 * v, np.zeros_like(u)), axis=-1)
    reference, ratio = fixed_training.canonical_target(
        np.rot90(xy, 2), np.rot90(xyz, 2)
    )
    np.testing.assert_allclose(reference, xy)
    assert ratio == pytest.approx(2 / 3)
