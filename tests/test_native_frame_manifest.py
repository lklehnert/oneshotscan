"""Native frame recovery preserves source identities and split assignments."""

import copy
import json

import cv2
import numpy as np
import pytest

from oneshotscan.data.native_frame_manifest import (
    file_sha256,
    prepare_native_frame_manifest,
)


@pytest.fixture
def raw_sources(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    image = root / "capture.png"
    assert cv2.imwrite(str(image), np.full((30, 50, 3), 127, dtype=np.uint8))
    digest = file_sha256(image)
    entries = [
        {
            "id": "doc3d-hf1-capture",
            "source_dataset": "doc3d",
            "split": "train",
            "path": "prepared/capture.npz",
            "source_sha256": {"image": digest},
        },
        {
            "id": "uvdoc-capture",
            "source_dataset": "uvdoc-raw",
            "split": "validation",
            "native_rgb_hw": [1920, 1080],
        },
    ]
    payload = {"samples": entries, "input_hw": [640, 640], "textures": []}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    index = root / "index.json"
    index.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "hf1-capture",
                        "split": "train",
                        "image": "capture.png",
                        "source_sha256": {"img": digest},
                    }
                ]
            }
        )
    )
    return manifest, index, tmp_path / "enriched.json", image


def test_recovery_uses_verified_image_shape_and_preserves_manifest(raw_sources):
    manifest, index, output, image = raw_sources
    before = manifest.read_bytes()
    payload = json.loads(before)
    result = prepare_native_frame_manifest(manifest, index, output)
    observed = json.loads(output.read_text())
    expected = copy.deepcopy(payload)
    expected["samples"][0]["native_rgb_hw"] = [30, 50]
    assert observed["samples"] == expected["samples"]
    assert observed["input_hw"] == payload["input_hw"]
    assert observed["textures"] == payload["textures"]
    assert manifest.read_bytes() == before
    assert result["recovered"] == 1
    assert result["output_sha256"] == file_sha256(output)
    assert result["parent_manifest_sha256"] == file_sha256(manifest)
    assert not observed["native_frame_metadata"]["geometry_arrays_changed"]
    assert not observed["native_frame_metadata"]["split_assignments_changed"]


@pytest.mark.parametrize(
    "change", ["bytes", "index_hash", "escape", "missing", "split"]
)
def test_recovery_rejects_unverified_or_unindexed_images(raw_sources, change):
    manifest, index, output, image = raw_sources
    data = json.loads(index.read_text())

    if change == "bytes":
        assert cv2.imwrite(str(image), np.zeros((30, 50, 3), dtype=np.uint8))
    elif change == "index_hash":
        data["samples"][0]["source_sha256"]["img"] = "0" * 64
    elif change == "escape":
        data["samples"][0]["image"] = "../capture.png"
    elif change == "split":
        data["samples"][0]["split"] = "validation"
    else:
        data["samples"] = []

    index.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        prepare_native_frame_manifest(manifest, index, output)

    assert not output.exists()


def test_recovery_does_not_fabricate_missing_validation_frames(raw_sources):
    manifest, index, output, image = raw_sources
    payload = json.loads(manifest.read_text())
    del payload["samples"][1]["native_rgb_hw"]
    manifest.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="Only missing Doc3D training frames"):
        prepare_native_frame_manifest(manifest, index, output)

    assert not output.exists()


def test_recovery_refuses_overwrite_or_relative_path_relocation(raw_sources):
    manifest, index, output, image = raw_sources
    output.write_text("preserve this")

    with pytest.raises(ValueError, match="new manifest beside"):
        prepare_native_frame_manifest(manifest, index, output)

    assert output.read_text() == "preserve this"

    with pytest.raises(ValueError, match="new manifest beside"):
        prepare_native_frame_manifest(
            manifest, index, output.parent / "other" / "m.json"
        )
