import hashlib

import pytest

pytest.importorskip("torch")

from oneshotscan.markers.train import (
    validate_checkpoint_manifest,
    validate_checkpoint_split,
)


def test_checkpoint_provenance_blocks_relabeling_training_geometry_as_test():
    metadata = {"train_geometries": ["train-1"], "validation_geometries": ["val-1"]}

    with pytest.raises(ValueError, match="leakage"):
        validate_checkpoint_split(metadata, [{"geometry_id": "train-1"}], "test")

    with pytest.raises(ValueError, match="leakage"):
        validate_checkpoint_split(metadata, [{"geometry_id": "val-1"}], "test")

    validate_checkpoint_split(metadata, [{"geometry_id": "new-test-1"}], "test")
    validate_checkpoint_split(metadata, [{"geometry_id": "val-1"}], "validation")


def test_missing_checkpoint_provenance_is_not_silently_accepted():
    with pytest.raises(ValueError, match="provenance"):
        validate_checkpoint_split({}, [{"geometry_id": "unknown"}], "test")


def test_calibration_and_export_require_original_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"schema_version": 1}', encoding="utf-8")
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata = {"manifest_sha256": fingerprint}
    validate_checkpoint_manifest(metadata, manifest)
    manifest.write_text('{"schema_version": 2}', encoding="utf-8")

    with pytest.raises(ValueError, match="original manifest"):
        validate_checkpoint_manifest(metadata, manifest)
