"""Camera-reference support, exact sampling and unclipped exposure controls."""

from dataclasses import asdict
import hashlib
import json

import numpy as np
import pytest
from scipy.special import erf

from oneshotscan.evaluation.defocus_reference_audit import (
    compare_profiles,
    sample_profiles,
)
from oneshotscan.geometry.chromatic_defocus import EdgeBlurConfig


def step_profiles(count=4):
    offsets = np.linspace(-4, 4, 33)
    sigma = np.array([0.5, 0.7, 0.9])
    profile = 0.2 + 0.6 * 0.5 * (1 + erf(offsets[:, None] / (np.sqrt(2) * sigma)))
    return np.repeat(profile[None], count, axis=0), offsets


def test_identical_camera_edges_retain_contrast_and_blur_support():
    profiles, offsets = step_profiles()
    measured = compare_profiles(profiles, profiles.copy(), offsets)
    assert measured["observed_valid"].all()
    assert measured["reference_in_range"].all()
    assert measured["reference_contrast_supported"].all()
    assert measured["reference_valid_blur_profile"].all()
    expected = np.tile(np.array([0.5, 0.7, 0.9]) ** 2, (4, 1))
    np.testing.assert_allclose(
        measured["observed_variance_source_px_squared"], expected, atol=0.006
    )


def test_digitally_added_ink_edge_has_no_blank_photo_contrast():
    profiles, offsets = step_profiles()
    blank = np.full_like(profiles, 0.7)
    measured = compare_profiles(profiles, blank, offsets)
    assert measured["observed_valid"].all()
    assert not measured["reference_contrast_supported"].any()
    assert not measured["reference_valid_blur_profile"].any()


def test_reference_exposure_overflow_is_reported_without_clipping():
    profiles, offsets = step_profiles()
    reference = profiles.copy()
    reference[0] *= 2
    reference[1] = np.nan
    measured = compare_profiles(profiles, reference, offsets)
    np.testing.assert_array_equal(
        measured["reference_in_range"], [False, False, True, True]
    )
    np.testing.assert_array_equal(
        measured["reference_valid_blur_profile"], [False, False, True, True]
    )


def test_nonthreshold_reference_edges_do_not_gain_support_from_fit_alone():
    profiles, offsets = step_profiles()
    reference = 0.5 + 0.05 * profiles
    measured = compare_profiles(profiles, reference, offsets)
    assert measured["reference_in_range"].all()
    assert not measured["reference_contrast_supported"].any()
    assert not measured["reference_valid_blur_profile"].any()


def test_sampling_replays_analytic_ramp_with_native_pixel_offsets():
    y, x = np.indices((32, 48), dtype=float)
    image = np.stack((x, 2 * x + y, y), axis=-1)
    points = np.array([[20.25, 15.5], [25, 12.5]])
    normals = np.array([[1, 0], [0, 1]])
    offsets = np.linspace(-4, 4, 33)
    profiles, supported = sample_profiles(image, points, normals, offsets)
    assert supported.all()
    np.testing.assert_allclose(profiles[0, :, 0], points[0, 0] + offsets)
    np.testing.assert_allclose(
        profiles[0, :, 1], 2 * (points[0, 0] + offsets) + points[0, 1]
    )
    np.testing.assert_allclose(profiles[1, :, 2], points[1, 1] + offsets)
    assert profiles.max() > 1


def test_sampling_marks_image_border_support_and_preserves_point_order():
    image = np.full((24, 32, 3), 0.7)
    points = np.array([[0, 0], [16, 12], [31, 23]])
    normals = np.tile([1, 0], (3, 1))
    profiles, supported = sample_profiles(
        image, points, normals, np.linspace(-4, 4, 33)
    )
    np.testing.assert_array_equal(supported, [False, True, False])
    np.testing.assert_allclose(profiles, 0.7)


def test_sampling_requires_unit_normals():
    image = np.zeros((20, 30, 3))

    with pytest.raises(ValueError, match="unit"):
        sample_profiles(image, [[10, 10]], [[2, 0]], np.linspace(-4, 4, 33))


def test_reference_comparison_rejects_mismatched_profiles():
    profiles, offsets = step_profiles()

    with pytest.raises(ValueError, match="identical"):
        compare_profiles(profiles, profiles[:2], offsets)


def test_empty_frozen_selection_is_countable():
    profiles = np.empty((0, 33, 3))
    measured = compare_profiles(profiles, profiles.copy(), np.linspace(-4, 4, 33))
    assert measured["observed_valid"].shape == (0,)
    assert measured["reference_valid_blur_profile"].shape == (0,)


def test_reference_threshold_uses_the_frozen_screen_configuration():
    profiles, offsets = step_profiles()
    low_contrast = 0.4 + profiles * 0.05
    default = compare_profiles(profiles, low_contrast, offsets)
    relaxed = compare_profiles(
        profiles,
        low_contrast,
        offsets,
        configuration=EdgeBlurConfig(minimum_contrast=0.02),
    )
    assert not default["reference_valid_blur_profile"].any()
    assert relaxed["reference_valid_blur_profile"].all()


def test_full_audit_reuses_frozen_locations_and_keeps_a_zero_edge_capture(
    tmp_path, monkeypatch
):
    import oneshotscan.evaluation.defocus_reference_audit as implementation

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    screen = tmp_path / "screen"
    screen.mkdir()
    _, x = np.indices((40, 50), dtype=float)
    values = 0.2 + 0.6 * 0.5 * (1 + erf((x - 24) / np.sqrt(2)))
    photo = np.repeat(values[..., None], 3, axis=-1).astype(np.float32)
    digest = hashlib.sha256(photo.tobytes()).hexdigest()
    points = np.array([[24, 15], [24, 25]], dtype=float)
    normals = np.tile([1, 0], (2, 1))
    offsets = np.linspace(-4, 4, 33)
    profiles, _ = sample_profiles(photo, points, normals, offsets)
    measured = compare_profiles(profiles, profiles, offsets)
    assert measured["observed_valid"].all()
    archive = screen / "edges.npz"
    np.savez_compressed(
        archive,
        points_source_px=points,
        normal_source_axes=normals,
        profile_offsets_source_px=offsets,
        variance_source_px_squared=measured["observed_variance_source_px_squared"],
        annotation_support=np.array([True, False]),
    )
    records = [
        {
            "id": "edges",
            "input_rgb_float_sha256": digest,
            "optical_archive": {
                "path": archive.name,
                "sha256": implementation.file_hash(archive),
            },
        },
        {"id": "zero-edges", "input_rgb_float_sha256": digest},
    ]
    original = {
        "manifest_sha256": implementation.file_hash(manifest),
        "configuration": asdict(EdgeBlurConfig()),
        "source_sha256": implementation.source_hashes(),
        "records": records,
    }
    (screen / "report.json").write_text(json.dumps(original))

    class FakePages:
        def __init__(self, path, split, *, seed):
            assert path == manifest and split == "validation" and seed == 29
            self.entries = [{"id": record["id"]} for record in records]

    calls = []

    def compose(pages, index, root, *, isotropic_augmentation, return_reference):
        assert isotropic_augmentation is True and return_reference is True
        calls.append(index)
        return photo, None, None, {"illumination_rgb": photo.copy()}, {}

    monkeypatch.setattr(implementation, "RGBPages", FakePages)
    monkeypatch.setattr(implementation, "native_validation_composition", compose)
    report = implementation.audit(manifest, tmp_path, screen, tmp_path / "audit")
    assert calls == [0, 1]
    assert report["qualifies_scanner_accuracy"] is False
    assert report["summary"]["captures"] == 2
    assert report["summary"]["selected_edges"] == 2
    assert report["summary"]["reference_valid_blur_profiles"] == 2
    assert report["summary"]["page_reference_valid_blur_profiles"] == 1
    assert report["records"][1]["selected_edges"] == 0
    saved = json.loads((tmp_path / "audit" / "report.json").read_text())
    assert saved == report

    with pytest.raises(FileExistsError, match="fresh"):
        implementation.audit(manifest, tmp_path, screen, tmp_path / "audit")

    archive.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="archive changed"):
        implementation.audit(manifest, tmp_path, screen, tmp_path / "tampered")

    original["records"] = records[:1]
    (screen / "report.json").write_text(json.dumps(original))

    with pytest.raises(ValueError, match="full ordered"):
        implementation.audit(manifest, tmp_path, screen, tmp_path / "partial")
