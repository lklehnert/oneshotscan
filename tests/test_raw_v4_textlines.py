"""Units, line-level cross-fitting, source-only rotation and raw composition."""

import numpy as np
import pytest

from oneshotscan.geometry.equivariant_grid import inverse_image_transform, uv_lattice
from oneshotscan.pipeline.raw_scan import sample_grid
from research.raw_v4_textlines.ocr import observations
from research.raw_v4_textlines.refine import refine, rotate_uv
from research.raw_v4_textlines.surface import basis, crossfit, fit_surface, line_error


def curved_lines(amplitude=6):
    u, v = np.meshgrid(np.linspace(0.05, 0.95, 30), np.linspace(0.1, 0.9, 20))
    baseline = 1199 * v + amplitude * np.sin(2 * np.pi * u) * np.sin(np.pi * v)
    groups = np.repeat(np.arange(len(v)), len(v[0]))
    uv = np.stack([u.ravel(), baseline.ravel() / 1199], -1)
    return uv, baseline.ravel(), groups


def test_spline_basis_has_77_coefficients_and_zero_boundaries():
    uv = uv_lattice((17, 19))
    design = basis(uv).reshape(17, 19, 77)
    np.testing.assert_array_equal(design[[0, -1]], 0)
    np.testing.assert_array_equal(design[:, [0, -1]], 0)
    assert design[8, 9].sum() == pytest.approx(1)


def test_affine_lines_require_no_correction():
    uv, _, groups = curved_lines()
    baseline = groups * 31 + 17 * uv[:, 0] + 50
    assert line_error(uv, baseline, groups) < 1e-10
    np.testing.assert_allclose(fit_surface(uv, baseline, groups), 0, atol=1e-9)


def test_pixel_unit_crossfit_passes_for_shared_synthetic_curvature():
    uv, baseline, groups = curved_lines()
    accepted, rows = crossfit(uv, baseline, groups)
    assert accepted
    assert all(row["before_px"] > 1 for row in rows)
    assert all(row["after_px"] < 0.5 * row["before_px"] for row in rows)


def test_small_curvature_remains_below_fixed_one_pixel_gate():
    uv, baseline, groups = curved_lines(amplitude=3)
    accepted, rows = crossfit(uv, baseline, groups)
    assert not accepted
    assert all(row["before_px"] < 1 for row in rows)


def test_measurement_returns_normalized_uv_but_pixel_baseline_y():
    image = np.ones((60, 200, 3), np.float32)
    words = []
    for index, left in enumerate((4, 42, 80, 118, 156)):
        for offset in (2, 9, 16):
            image[21:29, left + offset : left + offset + 4] = 0

        words.append(
            dict(
                left=str(left),
                top="20",
                width="24",
                height="10",
                block_num="1",
                par_num="1",
                line_num="1",
            )
        )

    uv, pixel_y, groups = observations(image, words)
    assert len(uv) == 5
    assert (uv >= 0).all() and (uv <= 1).all()
    np.testing.assert_array_equal(pixel_y, np.full(5, 28.0))
    np.testing.assert_allclose(uv[:, 1], pixel_y / 59)
    np.testing.assert_array_equal(groups, np.zeros(5, int))


@pytest.mark.parametrize("turns", range(4))
def test_analysis_rotation_does_not_change_output_material_chart(turns):
    uv = uv_lattice((7, 9))
    rotated = rotate_uv(uv, turns)
    original = inverse_image_transform(rotated, (2, 2), turns=turns)
    np.testing.assert_allclose(original, uv, atol=1e-15)


def test_empty_ocr_is_bit_exact_fallback(monkeypatch):
    monkeypatch.setattr("research.raw_v4_textlines.refine.recognize", lambda image: [])
    anchor = uv_lattice((45, 31)) * [180, 230] + [40, 50]
    result = refine(np.ones((320, 300, 3), np.float32), anchor)
    assert not result["geometry_diagnostics"]["used"]
    np.testing.assert_array_equal(result["xy"], anchor)
    assert result["observations"]["uv"].shape == (0, 2)
    assert result["observations"]["baseline_y"].size == 0


def test_synthetic_accepted_correction_composes_map_and_preserves_boundary(monkeypatch):
    monkeypatch.setattr(
        "research.raw_v4_textlines.refine.recognize", lambda image: [{}]
    )
    monkeypatch.setattr(
        "research.raw_v4_textlines.refine.observations",
        lambda image, words: curved_lines(),
    )
    anchor = uv_lattice((45, 31)) * [180, 230] + [40, 50]
    result = refine(np.ones((320, 300, 3), np.float32), anchor)
    assert result["geometry_diagnostics"]["used"]
    expected = sample_grid(anchor, uv_lattice((89, 61)))
    assert np.max(np.abs(result["xy"] - expected)) > 0.05
    np.testing.assert_array_equal(result["xy"][[0, -1]], expected[[0, -1]])
    np.testing.assert_array_equal(result["xy"][:, [0, -1]], expected[:, [0, -1]])
    np.testing.assert_array_equal(result["proposal"], result["xy"])


def test_insufficient_real_measurements_are_retained_on_fallback(monkeypatch):
    monkeypatch.setattr(
        "research.raw_v4_textlines.refine.recognize", lambda image: [{}]
    )
    uv, baseline, groups = curved_lines()
    keep = groups < 3
    monkeypatch.setattr(
        "research.raw_v4_textlines.refine.observations",
        lambda image, words: (uv[keep], baseline[keep], groups[keep]),
    )
    anchor = uv_lattice((45, 31)) * [180, 230] + [40, 50]
    result = refine(np.ones((320, 300, 3), np.float32), anchor)
    assert not result["geometry_diagnostics"]["used"]
    np.testing.assert_array_equal(result["xy"], anchor)
    np.testing.assert_array_equal(result["observations"]["uv"], uv[keep])
