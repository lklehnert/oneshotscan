"""Native-frame, provenance and independent score checks for atlas diagnostics."""

import copy
from pathlib import Path

import numpy as np
import pytest

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation.exemplar_atlas import (
    build_atlas,
    load_annotation,
    reference_from_composition,
    run_atlas_diagnostic,
    selected_candidate_errors,
)
from oneshotscan.evaluation.photo_geometry import METRIC_HW, sample_grid, unit_lattice
from oneshotscan.geometry.exemplar_atlas import page_corners


def composition_fixture(turns):
    grid = unit_lattice((5, 7))
    xy = grid * [10, 6] + [3, 1]
    image_hw = (100, 200) if turns % 2 == 0 else (200, 100)
    affine = np.column_stack((np.eye(2) * 0.8, (np.asarray(image_hw[::-1]) - 1) * 0.1))
    entry = {"id": "capture", "source_rgb_sha256": "rgb-hash"}
    record = {
        "id": "capture",
        "input_hw": list(image_hw),
        "composition": {
            "source_rgb_sha256": "rgb-hash",
            "source_rgb_hw": [100, 200],
            "composition_hw": list(image_hw),
            "quarter_turns_ccw": turns,
            "affine": affine.tolist(),
            "isotropic_augmentation": True,
        },
    }
    return xy, entry, record


@pytest.mark.parametrize("turns", range(4))
def test_native_frame_reconstruction_matches_independent_rotation_matrix(turns):
    xy, entry, record = composition_fixture(turns)
    reference, origin = reference_from_composition(xy, (10, 20), entry, record)
    rotations = (
        np.eye(3),
        np.array([[0, 1, 0], [-1, 0, 199], [0, 0, 1]]),
        np.array([[-1, 0, 199], [0, -1, 99], [0, 0, 1]]),
        np.array([[0, -1, 99], [1, 0, 0], [0, 0, 1]]),
    )
    resized = xy * 10 + 4.5
    homogeneous = np.concatenate((resized, np.ones((*xy.shape[:2], 1))), axis=-1)
    rotated = (homogeneous @ rotations[turns].T)[..., :2]
    affine = np.asarray(record["composition"]["affine"])
    expected = rotated @ affine[:, :2].T + affine[:, 2]
    expected_origin = int(np.argmin(page_corners(expected).sum(axis=-1)))
    expected = np.rot90(expected, expected_origin).copy()
    expected = sample_grid(expected, unit_lattice(METRIC_HW))
    assert origin == expected_origin
    np.testing.assert_allclose(reference, expected, atol=1e-12)


def test_native_reference_rejects_capture_hash_mismatch():
    xy, entry, record = composition_fixture(0)
    record["composition"]["source_rgb_sha256"] = "other-rgb-hash"

    with pytest.raises(ValueError, match="does not match its capture"):
        reference_from_composition(xy, (10, 20), entry, record)


def test_native_reference_rejects_wrong_rotated_dimensions():
    xy, entry, record = composition_fixture(1)
    record["input_hw"] = [100, 200]

    with pytest.raises(ValueError, match="dimensions"):
        reference_from_composition(xy, (10, 20), entry, record)


@pytest.mark.parametrize("kind", ["anisotropic", "legacy"])
def test_native_reference_rejects_changed_composition_policy(kind):
    xy, entry, record = composition_fixture(0)

    if kind == "anisotropic":
        record["composition"]["affine"][1][1] = 0.7
    else:
        record["composition"]["isotropic_augmentation"] = False

    with pytest.raises(ValueError, match="does not match its capture"):
        reference_from_composition(xy, (10, 20), entry, record)


def test_selected_candidate_reports_axis_specific_320_equivalent_units():
    material = unit_lattice((9, 7))
    reference = material * [1000, 500] + [100, 200]
    candidate = material + [0.003, 0.008]
    values, prediction = selected_candidate_errors(candidate, reference, (1080, 1920))
    expected_delta = np.broadcast_to([3, 4], reference.shape)
    np.testing.assert_allclose(prediction - reference, expected_delta, atol=1e-12)
    np.testing.assert_allclose(values["source_px"], 5, atol=1e-12)
    expected_normalized = np.linalg.norm(np.array([3, 4]) * [320 / 1920, 320 / 1080])
    np.testing.assert_allclose(values["320eq_px"], expected_normalized, atol=1e-12)


def test_selected_candidate_preserves_unsupported_penalties_in_both_units():
    material = unit_lattice((9, 7))
    reference = material * [1000, 500] + [100, 200]
    values, _ = selected_candidate_errors(
        np.full_like(material, 100), reference, (1080, 1920)
    )
    np.testing.assert_array_equal(values["source_px"], np.hypot(1080, 1920))
    np.testing.assert_array_equal(values["320eq_px"], np.hypot(320, 320))


def test_annotation_loader_does_not_require_or_decode_cached_rgb(tmp_path):
    xy = unit_lattice((9, 7))
    xyz = np.concatenate((xy, np.zeros((*xy.shape[:2], 1))), axis=-1)
    path = tmp_path / "labels.npz"
    np.savez_compressed(path, xy=xy, xyz=xyz)
    entry = {"path": path.name, "sha256": file_hash(path)}
    restored_xy, restored_xyz = load_annotation(tmp_path, entry)
    np.testing.assert_array_equal(restored_xy, xy)
    np.testing.assert_array_equal(restored_xyz, xyz)

    changed = copy.deepcopy(entry)
    changed["sha256"] = "changed"

    with pytest.raises(ValueError, match="recorded file hash"):
        load_annotation(tmp_path, changed)


def test_atlas_builder_rejects_validation_geometry_before_allocation(tmp_path):
    entry = {"split": "validation", "source_dataset": "uvdoc-raw"}

    with pytest.raises(ValueError, match="training entries only"):
        build_atlas(tmp_path, [entry], tmp_path)

    assert not (tmp_path / "atlas-fields.npy").exists()


def test_atlas_builder_refuses_to_overwrite_an_existing_bank(tmp_path):
    path = tmp_path / "atlas-fields.npy"
    path.write_bytes(b"preserved")
    entry = {"split": "train", "source_dataset": "doc3d"}

    with pytest.raises(FileExistsError, match="overwrite"):
        build_atlas(tmp_path, [entry], tmp_path)

    assert path.read_bytes() == b"preserved"


def test_experiment_requires_fresh_output_before_reading_inputs(tmp_path):
    with pytest.raises(FileExistsError, match="new output"):
        run_atlas_diagnostic(Path("missing"), Path("missing"), tmp_path)


@pytest.mark.parametrize("chunk", [0, -1, 0.5, True])
def test_bad_chunk_size_is_rejected_before_io(tmp_path, chunk):
    with pytest.raises(ValueError, match="positive atlas chunk"):
        run_atlas_diagnostic("missing", "missing", tmp_path / "new", chunk=chunk)

    assert not (tmp_path / "new").exists()


def test_unrecognized_manifest_is_rejected_before_output_creation(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    output = tmp_path / "new-output"

    with pytest.raises(ValueError, match="fixed expanded"):
        run_atlas_diagnostic(path, "missing-report", output)

    assert not output.exists()
