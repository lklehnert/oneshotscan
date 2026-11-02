import copy
import json

import numpy as np
from PIL import Image
import pytest

from oneshotscan.evaluation import native_information_audit as implementation


@pytest.fixture
def native_sources(tmp_path, monkeypatch):
    raw_root = tmp_path / "raw"
    uv_root = tmp_path / "uv"
    prepared_root = tmp_path / "prepared"

    for directory in (raw_root / "img", uv_root, prepared_root):
        directory.mkdir(parents=True)

    entries, raw_entries = [], []
    v, u = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5), indexing="ij")
    xy = 100 + 400 * np.stack((u, v), axis=-1)
    xyz = np.stack((2 * u, v, np.zeros_like(u)), axis=-1)

    for index in range(8):
        is_doc = index < 4
        identifier = (
            f"doc3d-hf1-sample-{index}"
            if is_doc
            else implementation.LEGACY_FIXED_IDS[index]
        )
        source_hw = (32, 32) if is_doc else (48, 32)
        image_path = (
            raw_root / "img" / f"{index}.png"
            if is_doc
            else uv_root / f"{identifier}.png"
        )
        Image.new("RGB", source_hw[::-1], (200, 210, 220)).save(image_path)
        image_hash = implementation.file_hash(image_path)
        prepared_path = prepared_root / f"{identifier}.npz"
        np.savez_compressed(prepared_path, xy=xy, xyz=xyz)
        entry = {
            "id": identifier,
            "split": "train",
            "source_dataset": "doc3d" if is_doc else "uvdoc-raw",
            "black_background_fraction": 0.0,
            "native_rgb_hw": list(source_hw),
            "path": prepared_path.name,
            "sha256": implementation.file_hash(prepared_path),
        }

        if is_doc:
            entry["source_sha256"] = {"image": image_hash}
            raw_entries.append(
                {
                    "id": identifier.removeprefix("doc3d-"),
                    "split": "train",
                    "image": str(image_path.relative_to(raw_root)),
                    "source_sha256": {"img": image_hash},
                }
            )
        else:
            entry["source_rgb_sha256"] = image_hash

        entries.append(entry)

    for index, identifier in enumerate(implementation.LEGACY_FIXED_IDS[:4]):
        entries.append(
            {
                "id": identifier,
                "split": "train",
                "source_dataset": "doc3d",
                "black_background_fraction": 0.6267860997194042 if index == 3 else 0.1,
                "source_sha256": {"image": "unused legacy capture"},
            }
        )

    entries.append(
        {"id": "held-out", "split": "validation", "source_dataset": "uvdoc-raw"}
    )
    assert set(implementation.LEGACY_FIXED_IDS).issubset(
        {entry["id"] for entry in entries}
    )
    textures = []

    for index in range(4):
        path = prepared_root / f"texture-{index}.png"
        Image.new("RGB", (17, 13), (index * 20, 30, 200)).save(path)
        textures.append(
            {
                "name": f"UVDoc_raw/textures/06-{index:02d}.png",
                "path": str(path),
                "sha256": implementation.file_hash(path),
                "family": "06",
                "split": "train",
            }
        )

    payload = {"samples": entries, "textures": textures, "input_hw": [640, 640]}
    manifest = prepared_root / "manifest.json"
    manifest.write_text(json.dumps(payload))
    index_path = raw_root / "index.json"
    index_payload = {"samples": raw_entries}
    index_path.write_text(json.dumps(index_payload))
    monkeypatch.setattr(
        implementation, "MANIFEST_SHA256", implementation.file_hash(manifest)
    )
    monkeypatch.setattr(
        implementation, "SOURCE_INDEX_SHA256", implementation.file_hash(index_path)
    )
    monkeypatch.setattr(implementation, "load_rgb_manifest", lambda path: payload)
    return manifest, index_path, uv_root, payload, index_payload


def test_native_audit_keeps_pixel_units_and_exposes_legacy_exclusion(
    native_sources, tmp_path
):
    manifest, index_path, uv_root, _, _ = native_sources
    output = tmp_path / "audit"
    report = implementation.audit_native_information(
        manifest, index_path, uv_root, output
    )
    assert report["complete"]
    assert report["qualifies_scanner_accuracy"] is False
    assert report["model_trained"] is False
    assert report["native_rgb_loaded_for_model"] is False
    assert report["selected_background_policy"]["compliant"]
    assert report["selected_background_policy"]["eligible_counts_by_source"] == {
        "doc3d": 4,
        "uvdoc-raw": 4,
    }
    legacy = report["legacy_fixed_eight_background_policy"]
    assert legacy["compliant"] is False
    assert legacy["blocked_captures"][0]["id"] == implementation.LEGACY_FIXED_IDS[3]
    assert report["grid33_annotation_floor_source_px"]["maximum"] < 1e-10
    first = report["training_captures"][0]
    np.testing.assert_allclose(first["native_xy_bounds_px"]["minimum"], [4.525, 4.525])
    np.testing.assert_allclose(
        first["native_xy_bounds_px"]["maximum"], [24.525, 24.525]
    )
    assert len(report["training_captures"]) == 8
    assert len(report["training_textures"]) == 4
    assert (output / "report.json").exists()

    with pytest.raises(FileExistsError, match="fresh"):
        implementation.audit_native_information(manifest, index_path, uv_root, output)


def test_changed_native_pixels_cannot_use_the_old_prepared_identity(
    native_sources, tmp_path
):
    manifest, index_path, uv_root, _, _ = native_sources
    path = uv_root / f"{implementation.LEGACY_FIXED_IDS[4]}.png"
    Image.new("RGB", (32, 48), (1, 2, 3)).save(path)
    output = tmp_path / "changed"

    with pytest.raises(ValueError, match="native RGB differs"):
        implementation.audit_native_information(manifest, index_path, uv_root, output)

    assert not output.exists()


def test_changed_manifest_or_index_stops_before_output_creation(
    native_sources, tmp_path
):
    manifest, index_path, uv_root, _, _ = native_sources
    index_path.write_text(index_path.read_text() + " ")
    output = tmp_path / "changed-index"

    with pytest.raises(ValueError, match="source index changed"):
        implementation.audit_native_information(manifest, index_path, uv_root, output)

    assert not output.exists()


def test_selection_requires_nonblack_expanded_training_inputs(native_sources):
    _, _, _, payload, source_index = native_sources
    original = copy.deepcopy(payload)
    selected, whole, policy = implementation.select_native_inputs(payload, source_index)
    assert payload == original
    assert whole["compliant"] is False
    assert policy["compliant"]
    assert all(
        entry["id"] not in implementation.LEGACY_FIXED_IDS[:4] for entry, _ in selected
    )
    source_index["samples"][0]["split"] = "validation"

    with pytest.raises(ValueError, match="training entry"):
        implementation.select_native_inputs(payload, source_index)


def test_duplicate_raw_ids_or_insufficient_inputs_are_rejected(native_sources):
    _, _, _, payload, source_index = native_sources
    duplicate = copy.deepcopy(source_index)
    duplicate["samples"].append(copy.deepcopy(duplicate["samples"][0]))

    with pytest.raises(ValueError, match="duplicate"):
        implementation.select_native_inputs(payload, duplicate)

    payload["samples"][0]["black_background_fraction"] = 0.5

    with pytest.raises(ValueError, match="Four nonblack"):
        implementation.select_native_inputs(payload, source_index)
