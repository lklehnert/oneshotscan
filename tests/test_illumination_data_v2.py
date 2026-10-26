import hashlib
import json

import numpy as np
import pytest

from oneshotscan.lighting.illumination_data_v2 import (
    DATA_SCHEMA,
    prepare,
    rectify_reference,
)


def test_higher_resolution_reference_preserves_full_nominal_extent_and_mask():
    y, x = np.mgrid[:120, :90]
    source = np.stack((x / 90, y / 120, np.full_like(x, 0.7, dtype=float)), axis=-1)
    rows, columns = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    grid = np.stack((15 + columns, 10 + rows), axis=-1).astype(float)
    paper = np.ones(source.shape[:2], dtype=bool)
    paper[20, 30] = False
    original = source.copy()
    image, valid = rectify_reference(source, paper, grid, (89, 61))

    np.testing.assert_array_equal(image, source[10:99, 15:76])
    np.testing.assert_array_equal(valid, paper[10:99, 15:76])
    np.testing.assert_array_equal(source, original)
    assert image.shape == (89, 61, 3) and valid.shape == (89, 61)


def test_reference_adapter_rejects_mismatched_geometry_before_sampling():
    image = np.ones((120, 90, 3), dtype=np.float32)
    paper = np.ones((120, 90), dtype=bool)
    grid = np.zeros((89, 61, 2))
    grid[0, 0] = np.nan

    with pytest.raises(ValueError, match="89x61 geometry"):
        rectify_reference(image, paper, grid)

    with pytest.raises(ValueError, match="89x61 geometry"):
        rectify_reference(image, paper[..., None], np.nan_to_num(grid))


def test_prepare_rejects_non_development_geometry_before_writing(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    protocol = parent / "protocol.json"
    protocol.write_text(json.dumps({"schema": DATA_SCHEMA}))
    manifest = parent / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": DATA_SCHEMA,
                "source_dataset": "uvdoc-raw",
                "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
                "samples": [
                    {
                        "source_dataset": "uvdoc-raw",
                        "split": "validation",
                        "id": "12_00000_1",
                        "session": "12",
                        "geometry_id": "uvdoc-raw-12-00000",
                    }
                ],
                "textures": [],
            }
        )
    )
    destination = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="frozen UVDoc development split"):
        prepare(manifest, "unused", "unused", destination)

    assert not destination.exists()
