import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.cli import parser
from oneshotscan.data.io import load_sample, read_manifest, write_json
from oneshotscan.markers.virtual_uv import (
    HIERARCHICAL_PROFILE,
    PROFILE,
    fit_uvdoc_appearance,
    prepare_virtual_development,
)


def test_virtual_corpus_rejects_non_uvdoc_and_invalid_flags_before_writing(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    (source / "unused.npz").touch()
    manifest = source / "manifest.json"
    write_json(
        manifest,
        {
            "schema_version": 1,
            "samples": [
                {
                    "id": "00_00000_1",
                    "geometry_id": "negative-source-only",
                    "path": "unused.npz",
                    "split": "train",
                    "source_dataset": "synthetic-strip",
                }
            ],
        },
    )
    output = tmp_path / "forbidden"

    with pytest.raises(ValueError, match="UVDoc raw train/validation"):
        prepare_virtual_development(
            manifest,
            "absent",
            "absent",
            output,
            split="development",
        )

    with pytest.raises(ValueError, match="boolean hierarchical"):
        prepare_virtual_development(
            manifest,
            "absent",
            "absent",
            output,
            split="development",
            hierarchical_anchors="false",
        )

    with pytest.raises(ValueError, match="train/validation"):
        prepare_virtual_development(manifest, "absent", "absent", output, split="test")

    assert not output.exists()


@pytest.mark.parametrize("hierarchical", [False, True])
def test_actual_uvdoc_corpus_preserves_source_and_labels_and_never_opens_test(
    tmp_path,
    hierarchical,
):
    project = Path(__file__).resolve().parents[1]
    original_manifest = project / "data/uvdoc-interior-512/manifest.json"
    raw = project / "data/uvdoc-raw-development"

    if not original_manifest.is_file() or not raw.is_dir():
        pytest.skip("UVDoc development captures are not installed")

    entries = read_manifest(original_manifest)
    selected = [
        next(entry for entry in entries if entry["split"] == split)
        for split in ("train", "validation")
    ]
    source = tmp_path / "source"
    source.mkdir()

    for entry in selected:
        target = source / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original_manifest.parent / entry["path"], target)
        target = source / "dense_annotations" / (entry["id"] + ".npz")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            original_manifest.parent / "dense_annotations" / target.name, target
        )

    # Intentionally unreadable numeric fixture: selection must exclude it before
    # loading samples or looking for a raw image. It is never a training input.
    (source / "unused-test.npz").touch()
    placeholder = {
        "id": "99_00000_1",
        "path": "unused-test.npz",
        "split": "test",
        "geometry_id": "unreadable-test-fixture",
        "source_dataset": "uvdoc-raw",
    }
    manifest = source / "manifest.json"
    write_json(manifest, {"schema_version": 1, "samples": [*selected, placeholder]})
    appearance = tmp_path / "appearance.npz"
    fit_uvdoc_appearance(
        manifest, raw, appearance, capture_count=1, patches_per_capture=4
    )
    output = tmp_path / "derived"
    report = prepare_virtual_development(
        manifest,
        raw,
        appearance,
        output,
        split="development",
        hierarchical_anchors=hierarchical,
    )

    assert read_manifest(output / "manifest.json") == selected
    assert report["split_counts"] == {"train": 1, "validation": 1}
    assert report["profile"] == (HIERARCHICAL_PROFILE if hierarchical else PROFILE)
    assert not (output / "unused-test.npz").exists()
    assert not (output / "native/samples/uv/99_00000_1.png").exists()

    for entry in selected:
        original = load_sample(source / entry["path"])
        derived = load_sample(output / entry["path"])

        for name in ("xy", "visible", "source_rgb", "node_xyz"):
            np.testing.assert_array_equal(
                getattr(derived, name), getattr(original, name)
            )

        assert derived.metadata["geometry_id"] == entry["geometry_id"]
        receipt = derived.metadata["marker_derivation"]
        assert receipt["hierarchical_anchors"] is hierarchical
        assert receipt["source_rgb_pixels_changed"] is False
        assert (
            receipt["parent_manifest_sha256"]
            == hashlib.sha256(manifest.read_bytes()).hexdigest()
        )
        assert (output / "native/samples/uv" / (entry["id"] + ".png")).is_file()

        annotation = Path("dense_annotations") / (entry["id"] + ".npz")
        assert (source / annotation).read_bytes() == (output / annotation).read_bytes()

    with pytest.raises(FileExistsError, match="fresh output"):
        prepare_virtual_development(
            manifest,
            raw,
            appearance,
            output,
            split="development",
        )


def test_virtual_corpus_cli_exposes_both_controlled_profiles():
    arguments = parser().parse_args(
        [
            "uvdoc-virtual-import",
            "--manifest",
            "unused",
            "--raw",
            "unused",
            "--appearance",
            "unused",
            "--output",
            "unused",
            "--split",
            "development",
            "--hierarchical-anchors",
        ]
    )

    assert arguments.split == "development"
    assert arguments.hierarchical_anchors
    assert callable(arguments.handler)
