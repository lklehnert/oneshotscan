import hashlib
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.markers.coded_data import prepare_coded_uvdoc
from oneshotscan.data.io import load_sample, read_manifest, write_json


def minimal_manifest(
    root, *, source="uvdoc-raw", split="train", identifier="00_00000_1"
):
    root.mkdir()
    (root / "sample.npz").touch()
    path = root / "manifest.json"
    write_json(
        path,
        {
            "schema_version": 1,
            "samples": [
                {
                    "id": identifier,
                    "path": "sample.npz",
                    "geometry_id": "unit-test-only",
                    "source_dataset": source,
                    "split": split,
                }
            ],
        },
    )
    return path


@pytest.mark.parametrize(
    "source,split", [("synthetic-strip", "train"), ("uvdoc-raw", "test")]
)
def test_coded_data_reject_other_sources_and_test_captures_before_writing(
    tmp_path, source, split
):
    manifest = minimal_manifest(tmp_path / "input", source=source, split=split)
    output = tmp_path / "forbidden-output"

    with pytest.raises(ValueError, match="UVDoc raw train/validation"):
        prepare_coded_uvdoc(manifest, tmp_path / "unused-raw", output)

    assert not output.exists()


def test_coded_data_reject_unsafe_capture_identifiers_before_writing(tmp_path):
    manifest = minimal_manifest(tmp_path / "input", identifier="../unsafe")
    output = tmp_path / "forbidden-output"

    with pytest.raises(ValueError, match="Unsafe"):
        prepare_coded_uvdoc(manifest, tmp_path / "unused-raw", output)

    assert not output.exists()


def test_real_uvdoc_derivation_preserves_source_pixels_targets_and_split(tmp_path):
    project = Path(__file__).resolve().parents[1]
    development = project / "data/uvdoc-interior-512"
    raw = project / "data/uvdoc-raw-development"
    identifier = "00_00000_1"
    original_path = development / "samples" / (identifier + ".npz")

    if (
        not original_path.is_file()
        or not (raw / "samples/uv" / (identifier + ".png")).is_file()
    ):
        pytest.skip("The reserved real UVDoc training fixture is not installed")

    original_hash = hashlib.sha256(original_path.read_bytes()).hexdigest()
    sample = load_sample(original_path)
    source = tmp_path / "source"
    (source / "samples").mkdir(parents=True)
    (source / "dense_annotations").mkdir()
    shutil.copyfile(original_path, source / "samples" / original_path.name)
    shutil.copyfile(
        development / "dense_annotations" / original_path.name,
        source / "dense_annotations" / original_path.name,
    )
    entry = {
        "id": identifier,
        "path": "samples/" + original_path.name,
        "geometry_id": sample.metadata["geometry_id"],
        "source_dataset": "uvdoc-raw",
        "split": "train",
        "session": "00",
    }
    manifest = source / "manifest.json"
    write_json(manifest, {"schema_version": 1, "samples": [entry]})
    output = tmp_path / "derived"
    report = prepare_coded_uvdoc(manifest, raw, output)
    derived = load_sample(output / entry["path"])
    result_entries = read_manifest(output / "manifest.json")

    np.testing.assert_array_equal(derived.source_rgb, sample.source_rgb)
    np.testing.assert_array_equal(derived.xy, sample.xy)
    np.testing.assert_array_equal(derived.visible, sample.visible)
    np.testing.assert_array_equal(derived.node_xyz, sample.node_xyz)
    assert not np.array_equal(derived.image, sample.image)
    assert result_entries == [entry]
    assert derived.metadata["marker_exposure"] == "virtual-coded-uvdoc-raw"
    assert (
        derived.metadata["marker_derivation"]["parent_sample_sha256"] == original_hash
    )
    assert hashlib.sha256(original_path.read_bytes()).hexdigest() == original_hash
    assert report["captures"] == 1
    assert report["rendered_codes_per_capture"] == {4: 1}
    assert report["source_rgb_pixels_changed"] is False
    assert (output / "native/samples/uv" / (identifier + ".png")).is_file()
