"""Photo-frame, endpoint and provenance controls for geometry-code labels."""

import hashlib
import json

import numpy as np
import pytest
import torch

from oneshotscan.geometry import geometry_code_data as data


def geometry_labels():
    vertical, horizontal = np.meshgrid(
        np.linspace(0, 1, 5), np.linspace(0, 1, 7), indexing="ij"
    )
    xy = np.dstack((10 + horizontal * 79, 5 + vertical * 69))
    xyz = np.dstack((horizontal * 2, vertical * 3, np.zeros_like(horizontal)))
    return xy, xyz


@pytest.fixture
def label_manifest(tmp_path, monkeypatch):
    xy, xyz = geometry_labels()
    samples = []

    for identifier, source, split in (
        ("doc-train", "doc3d", "train"),
        ("uv-train", "uvdoc-raw", "train"),
        ("uv-validation", "uvdoc-raw", "validation"),
    ):
        path = tmp_path / (identifier + ".npz")
        np.savez(path, xy=xy, xyz=xyz)
        samples.append(
            {
                "id": identifier,
                "source_dataset": source,
                "split": split,
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )

    payload = {"input_hw": [80, 100], "samples": samples}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    monkeypatch.setattr(data, "load_rgb_manifest", lambda path: payload)
    return manifest, payload


def test_target_uses_explicit_photo_axes_and_preserves_all_four_corners():
    xy, xyz = geometry_labels()
    target, aspect, origin = data.geometry_code_target(xy, xyz, (80, 100), (33, 25))
    assert target.shape == (2, 33, 25)
    assert origin == 0
    assert aspect == pytest.approx(np.log(2 / 3))
    actual = target.permute(1, 2, 0).numpy()
    recovered = (actual + 1) / 2 * [99, 79]
    expected = xy[[0, 0, -1, -1], [0, -1, -1, 0]]
    np.testing.assert_allclose(
        recovered[[0, 0, -1, -1], [0, -1, -1, 0]], expected, atol=1e-5, rtol=0
    )


def test_quarter_turn_changes_source_axes_and_swaps_material_aspect():
    xy, xyz = geometry_labels()
    affine = np.array([[0, -1, 79], [1, 0, 0]], dtype=float)
    target, aspect, origin = data.geometry_code_target(
        xy, xyz, (100, 80), (33, 25), affine=affine
    )
    assert origin == 3
    assert aspect == pytest.approx(np.log(3 / 2))
    expected = np.rot90(xy @ affine[:, :2].T + affine[:, 2], origin)
    actual = target.permute(1, 2, 0).numpy()
    recovered = (actual + 1) / 2 * [79, 99]
    np.testing.assert_allclose(
        recovered[[0, 0, -1, -1], [0, -1, -1, 0]],
        expected[[0, 0, -1, -1], [0, -1, -1, 0]],
        atol=1e-5,
        rtol=0,
    )


def test_training_affines_have_reproducible_positive_orientation():
    first = np.random.default_rng(7531)
    second = np.random.default_rng(7531)

    for _ in range(12):
        actual = data.geometry_code_affine((640, 640), first)
        expected = data.geometry_code_affine((640, 640), second)
        np.testing.assert_array_equal(actual, expected)
        assert np.linalg.det(actual[:, :2]) > 0


def test_loader_reads_only_verified_geometry_and_training_batches_are_reproducible(
    label_manifest,
):
    manifest, _ = label_manifest
    pages = data.GeometryCodePages(manifest, "train", grid_hw=(33, 25))
    assert len(pages) == 2
    assert set(pages.samples[0]) == {"xy", "xyz"}
    assert not set(pages.training_ids) & set(pages.validation_ids)
    first = pages.batch([0, 1], augment=True, rng=np.random.default_rng(7541))
    second = pages.batch([0, 1], augment=True, rng=np.random.default_rng(7541))
    assert first["geometry"].shape == (2, 2, 33, 25)
    assert first["identifiers"] == ("doc-train", "uv-train")
    torch.testing.assert_close(first["geometry"], second["geometry"], rtol=0, atol=0)
    torch.testing.assert_close(
        first["log_aspect"], second["log_aspect"], rtol=0, atol=0
    )


def test_validation_never_receives_random_geometry_augmentation(label_manifest):
    manifest, _ = label_manifest
    pages = data.GeometryCodePages(manifest, "validation", grid_hw=(33, 25))

    with pytest.raises(ValueError, match="restricted to training"):
        pages.batch([0], augment=True, rng=np.random.default_rng(1))

    result = pages.batch([0])
    assert result["identifiers"] == ("uv-validation",)


def test_changed_annotation_hash_is_rejected(label_manifest):
    manifest, payload = label_manifest
    payload["samples"][0]["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="hash has changed"):
        data.GeometryCodePages(manifest, "train", grid_hw=(33, 25))


def test_unapproved_dataset_and_split_leakage_are_rejected(label_manifest):
    manifest, payload = label_manifest
    payload["samples"][0]["source_dataset"] = "other"

    with pytest.raises(ValueError, match="Only provenance-checked"):
        data.GeometryCodePages(manifest, "train", grid_hw=(33, 25))

    payload["samples"][0]["source_dataset"] = "doc3d"
    payload["samples"][-1]["id"] = payload["samples"][0]["id"]

    with pytest.raises(ValueError, match="identities must be disjoint"):
        data.GeometryCodePages(manifest, "train", grid_hw=(33, 25))


def test_annotation_paths_cannot_leave_manifest_root(label_manifest):
    manifest, payload = label_manifest
    payload["samples"][0]["path"] = "../outside.npz"

    with pytest.raises(ValueError, match="inside their root"):
        data.GeometryCodePages(manifest, "train", grid_hw=(33, 25))


@pytest.mark.parametrize(
    "affine", [np.full((2, 3), np.nan), np.zeros((3, 3)), [[-1, 0, 0], [0, 1, 0]]]
)
def test_invalid_or_reflecting_photo_augmentation_is_rejected(affine):
    xy, xyz = geometry_labels()

    with pytest.raises(ValueError, match="augmentation"):
        data.geometry_code_target(xy, xyz, (80, 100), (33, 25), affine=affine)


def test_invalid_material_labels_fail_before_target_construction():
    xy, xyz = geometry_labels()

    with pytest.raises(ValueError, match="positive page aspect"):
        data.geometry_code_target(xy, xyz * 0, (80, 100), (33, 25))

    xy[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="Finite geometry labels"):
        data.geometry_code_target(xy, xyz, (80, 100), (33, 25))
