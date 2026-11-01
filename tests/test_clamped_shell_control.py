import numpy as np
import pytest

from oneshotscan.evaluation.clamped_shell_control import (
    SHARED_CASES,
    arm_settings,
    material_height,
    scoring_errors,
    selected_entries,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice
from oneshotscan.geometry.camera_sheet import project_sheet
from oneshotscan.geometry.clamped_shell import ShellSettings


def fake_manifest():
    samples = []

    for source in ("doc3d", "uvdoc-raw"):
        samples.extend(
            {"id": f"{source}-{index}", "split": "train", "source_dataset": source}
            for index in range(10)
        )

    identifiers = [*SHARED_CASES, *(f"validation-{index}" for index in range(123))]
    samples.extend(
        {"id": identifier, "split": "validation", "source_dataset": "uvdoc-raw"}
        for identifier in identifiers
    )
    return {"samples": samples}


def flat_sheet():
    uv = unit_lattice((9, 7))
    return np.dstack((uv * 0.8 - 0.4, np.zeros(uv.shape[:2])))


def affine_camera():
    return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)


def test_training_control_is_balanced_distinct_disjoint_and_seeded():
    payload = fake_manifest()
    first = selected_entries(payload, "training-eight", 113)
    second = selected_entries(payload, "training-eight", 113)
    third = selected_entries(payload, "training-eight", 114)
    assert first == second
    assert first != third
    assert len({entry["id"] for entry in first}) == 8
    assert {entry["split"] for entry in first} == {"train"}
    assert sum(entry["source_dataset"] == "doc3d" for entry in first) == 4


def test_native_controls_use_the_fixed_split_and_common_cases():
    payload = fake_manifest()
    shared = selected_entries(payload, "native-three", 0)
    full = selected_entries(payload, "native126", 0)
    assert {entry["id"] for entry in shared} == set(SHARED_CASES)
    assert len(full) == 126


def test_incomplete_native_split_is_rejected():
    payload = fake_manifest()
    payload["samples"].pop()

    with pytest.raises(ValueError):
        selected_entries(payload, "native126", 0)


def test_declared_arms_cover_stiffness_body_force_and_boundary_slope_controls():
    arms = arm_settings(ShellSettings(rows=17, cols=13, iterations=25))
    assert len(arms) == 12
    assert {value.bending_ratio for value in arms.values()} == {1e-8, 1e-6, 1e-4}
    assert {value.clamped_rings for value in arms.values()} == {1, 2}
    assert {value.body_mode for value in arms.values()} == {"zero", "initial-force-fit"}
    assert {value.iterations for value in arms.values()} == {25}


def test_material_height_uses_intrinsic_lengths():
    sheet = flat_sheet()
    sheet[..., 1] *= 1.4
    assert material_height(sheet) == pytest.approx(1.4)


def test_scoring_preserves_every_site_and_both_pixel_units():
    uv = unit_lattice((177, 121))
    expected_sheet = np.dstack((uv * 0.8 - 0.4, np.zeros(uv.shape[:2])))
    expected, _, _ = project_sheet(expected_sheet, affine_camera(), (200, 300))
    expected[..., 0] += 1
    native, analysis, _, supported = scoring_errors(
        flat_sheet(), affine_camera(), (200, 300), expected
    )
    np.testing.assert_allclose(native, 1, atol=1e-12)
    np.testing.assert_allclose(analysis, 640 / 300, atol=1e-12)
    assert len(native) == 177 * 121
    assert supported.all()


def test_outside_photo_and_invalid_depth_receive_full_diagonal_penalties():
    expected = np.zeros((177, 121, 2))
    sheet = flat_sheet()
    sheet[..., 0] += 5
    native, analysis, _, supported = scoring_errors(
        sheet, affine_camera(), (200, 300), expected
    )
    np.testing.assert_array_equal(native, np.full(177 * 121, np.hypot(200, 300)))
    np.testing.assert_array_equal(analysis, np.full(177 * 121, np.hypot(640, 640)))
    assert not supported.any()

    camera = affine_camera()
    camera[2, 3] = -1
    native, _, _, supported = scoring_errors(flat_sheet(), camera, (200, 300), expected)
    np.testing.assert_array_equal(native, np.full(177 * 121, np.hypot(200, 300)))
    assert not supported.any()
