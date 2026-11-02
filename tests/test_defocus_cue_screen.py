"""Annotation separation and spatial controls for spectral-blur screening."""

import json

import numpy as np
import pytest

from oneshotscan.evaluation.defocus_cue_screen import (
    annotation_depth_at_points,
    feature_designs,
    spatial_holdout,
)


def sample_locations():
    y, x = np.meshgrid(np.linspace(20, 220, 8), np.linspace(25, 295, 8), indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def test_spectral_design_separates_common_blur_and_position_controls():
    points = sample_locations()
    variances = np.tile([0.4, 0.7, 1.2], (len(points), 1))
    designs = feature_designs(points, variances, (240, 320))
    shifted = feature_designs(points, variances + 1.3, (240, 320))
    np.testing.assert_allclose(
        designs["spectral_variance_differences"],
        np.tile([-0.3, 0.5], (len(points), 1)),
    )
    np.testing.assert_allclose(
        shifted["spectral_variance_differences"],
        designs["spectral_variance_differences"],
    )
    assert designs["image_position_quadratic"].shape == (64, 5)
    assert designs["image_position_plus_spectral_differences"].shape == (64, 7)


def test_spatial_holdout_recovers_injected_optical_signal():
    points = sample_locations()
    rng = np.random.default_rng(331)
    variances = rng.uniform(0.3, 1.6, (len(points), 3))
    designs = feature_designs(points, variances, (240, 320))
    differences = designs["spectral_variance_differences"]
    target = 1 + differences @ [0.02, -0.03]
    records, errors, split = spatial_holdout(designs, target, points, (240, 320))
    np.testing.assert_allclose(errors["spectral_variance_differences"], 0, atol=1e-12)
    assert records["spectral_variance_differences"]["heldout_edge_count"] == 64
    assert records["spectral_variance_differences"][
        "r2_against_constant_training_mean"
    ] == pytest.approx(1)
    assert (
        records["image_position_quadratic"]["r2_against_constant_training_mean"] < 0.5
    )
    assert split.sum() == 32


def test_no_depth_variation_does_not_invent_an_r2_score():
    points = sample_locations()
    designs = feature_designs(points, np.ones((len(points), 3)), (240, 320))
    records, errors, _ = spatial_holdout(designs, np.ones(64), points, (240, 320))

    for name, record in records.items():
        assert record["r2_against_constant_training_mean"] is None
        np.testing.assert_allclose(errors[name], 0, atol=1e-12)


def test_missing_or_one_sided_edges_are_reportable_failures():
    points = sample_locations()
    designs = feature_designs(points, np.ones((len(points), 3)), (240, 320))

    with pytest.raises(ValueError, match="32"):
        spatial_holdout(
            {"blur": designs["all_channel_variances"][:12]},
            np.ones(12),
            points[:12],
            (240, 320),
        )

    with pytest.raises(ValueError, match="twelve"):
        spatial_holdout(designs, np.ones(64), points / 4, (240, 320))


def test_annotation_depth_interpolation_has_no_rgb_selection_role():
    v, u = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 9), indexing="ij")
    xyz = np.stack(
        (u - 0.5, v - 0.5, 0.15 * np.sin(u * np.pi) * np.cos(v * np.pi)), axis=-1
    )
    camera_xyz = xyz + [0, 0, 3]
    xy = camera_xyz[..., :2] / camera_xyz[..., 2:] * 250 + [160, 120]
    selected = xy.reshape(-1, 2)[::3]
    queries = np.vstack((selected, [-10, -10]))
    depth, supported, diagnostic = annotation_depth_at_points(
        xy, xyz, queries, (240, 320)
    )
    expected = np.median(camera_xyz[..., 2]) / camera_xyz[..., 2].ravel()[::3]
    np.testing.assert_allclose(depth[:-1], expected, atol=2e-5)
    assert supported[:-1].all()
    assert not supported[-1]
    assert np.isnan(depth[-1])
    assert diagnostic["annotation_camera_error_source_px"]["maximum"] < 1e-3
    assert diagnostic["physical_depth_identified"] is False


def test_native_screen_keeps_rgb_failures_and_zero_edge_captures(tmp_path, monkeypatch):
    import oneshotscan.evaluation.defocus_cue_screen as implementation

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": []}))

    class FakePages:
        def __init__(self, path, split, *, seed):
            assert path == manifest and split == "validation"
            self.entries = [{"id": "missing-page"}, {"id": "no-optical-edges"}]
            self.samples = [{}, {}]

    def composition(pages, index, root, *, isotropic_augmentation):
        assert isotropic_augmentation is True
        return (
            np.full((40, 60, 3), 0.5 + index * 0.1, dtype=np.float32),
            None,
            None,
            {"index": index},
        )

    def extract(photo, *, configuration):
        if photo[0, 0, 0] == 0.5:
            raise ValueError("No contrast page")

        return {
            "points_source_px": np.empty((0, 2)),
            "variance_source_px_squared": np.empty((0, 3)),
            "diagnostics": {"accepted_edges": 0, "uses_learned_weights": False},
        }

    def annotation_forbidden(*args, **kwargs):
        raise AssertionError(
            "No RGB-selected edges means there is nothing to calibrate"
        )

    monkeypatch.setattr(implementation, "RGBPages", FakePages)
    monkeypatch.setattr(implementation, "native_validation_composition", composition)
    monkeypatch.setattr(implementation, "spectral_edge_blur", extract)
    monkeypatch.setattr(
        implementation, "annotation_depth_at_points", annotation_forbidden
    )
    report = implementation.screen(manifest, tmp_path, tmp_path / "screen")
    assert report["qualifies_scanner_accuracy"] is False
    assert report["summary"]["captures"] == 2
    assert report["summary"]["calibrated_captures"] == 0
    assert report["summary"]["uncalibrated_captures"] == 2
    assert [row["status"] for row in report["records"]] == [
        "rgb_selection_failed",
        "insufficient_optical_edges",
    ]
    saved = json.loads((tmp_path / "screen" / "report.json").read_text())
    assert saved["summary"] == report["summary"]
