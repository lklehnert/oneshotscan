"""Analytic RGB-boundary fixtures, not optimizer or benchmark training data."""

import numpy as np
import pytest

import oneshotscan.geometry.boundary_refinement as refinement
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.pipeline.raw_scan import render_raw, sample_grid


def rectangle_grid(bounds=(60.5, 40.5, 259.5, 215.5), shape=(21, 17)):
    left, top, right, bottom = bounds
    x, y = np.meshgrid(
        np.linspace(left, right, shape[1]), np.linspace(top, bottom, shape[0])
    )
    return np.stack((x, y), axis=-1)


def paper_fixture():
    truth = rectangle_grid()
    photo = np.full((256, 320, 3), 0.15, dtype=np.float32)
    photo[41:216, 61:260] = [0.9, 0.88, 0.86]
    center = np.array([160.0, 128.0])
    prior = center + 0.98 * (truth - center)
    return photo, truth, prior


def perimeter_values(array):
    return np.concatenate((array[0], array[-1], array[1:-1, 0], array[1:-1, -1]))


def test_analytic_rectangle_moves_toward_measured_paper_edges():
    photo, truth, prior = paper_fixture()
    result = refinement.refine_boundary_grid(photo, prior)
    before = np.linalg.norm(prior - truth, axis=-1)
    after = np.linalg.norm(result.xy - truth, axis=-1)
    assert result.diagnostics["status"] == "refined"
    assert result.diagnostics["supporting_sides"] == 4
    assert result.diagnostics["constraint_count"] >= 40
    assert perimeter_values(after).mean() < 0.7 * perimeter_values(before).mean()
    assert after.mean() < before.mean()
    assert refinement.cell_jacobians(result.xy).min() > 0
    assert result.diagnostics["minimum_cell_jacobian_ratio"] >= 0.25
    assert np.linalg.norm(result.xy[1:-1, 1:-1] - prior[1:-1, 1:-1]).max() > 0


def test_curved_analytic_page_boundary_gets_smooth_supported_corrections():
    import cv2

    height, width = 384, 320
    u, v = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 29))
    truth = np.stack((
        50.5 + 219 * u + 5 * np.sin(np.pi * v),
        45.5 + 289 * v + 4 * np.sin(np.pi * u),
    ), axis=-1)
    contour = np.concatenate((truth[0], truth[1:, -1], truth[-1, -2::-1],
                              truth[-2:0:-1, 0]))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
    photo = np.full((height, width, 3), 0.12, dtype=np.float32)
    photo[mask > 0] = 0.92
    prior = np.array([160, 192]) + 0.98 * (truth - [160, 192])
    result = refinement.refine_boundary_grid(photo, prior)
    assert result.diagnostics["status"] == "refined"
    before = perimeter_values(np.linalg.norm(prior - truth, axis=-1)).mean()
    after = perimeter_values(np.linalg.norm(result.xy - truth, axis=-1)).mean()
    assert after < before
    assert refinement.cell_jacobians(result.xy).min() > 0


@pytest.mark.parametrize("kind", ["constant", "weak-contrast", "thin-text"])
def test_absent_weak_or_text_only_edges_retain_the_map_exactly(kind):
    photo, _, prior = paper_fixture()
    if kind == "constant":
        photo[:] = 0.75
    elif kind == "weak-contrast":
        photo[:] = 0.56
        photo[41:216, 61:260] = 0.60
    else:
        photo[:] = 0.9
        photo[38:41, 55:266] = 0.1
        photo[216:219, 55:266] = 0.1
        photo[35:222, 58:61] = 0.1
        photo[35:222, 260:263] = 0.1
    result = refinement.refine_boundary_grid(photo, prior)
    np.testing.assert_array_equal(result.xy, prior)
    assert result.diagnostics["status"] == "unchanged"
    assert result.diagnostics["maximum_displacement_source_px"] == 0


def test_one_reliable_side_does_not_move_the_whole_page():
    photo = np.full((256, 320, 3), 0.9, dtype=np.float32)
    photo[:41] = 0.15
    _, _, prior = paper_fixture()
    result = refinement.refine_boundary_grid(photo, prior)
    assert result.diagnostics["supporting_sides"] == 1
    assert result.diagnostics["status"] == "unchanged"
    np.testing.assert_array_equal(result.xy, prior)


def test_source_and_input_grid_are_not_mutated_and_texture_is_only_sampled():
    photo, _, prior = paper_fixture()
    photo[80:180, 100:220] = np.random.default_rng(27).random((100, 120, 3))
    original_photo, original_grid = photo.copy(), prior.copy()
    result = refinement.refine_boundary_grid(photo, prior)
    np.testing.assert_array_equal(photo, original_photo)
    np.testing.assert_array_equal(prior, original_grid)
    image, valid = render_raw(photo, result.xy, (177, 121))
    u, v = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 1, 177))
    locations = sample_grid(result.xy, np.stack((u, v), axis=-1))
    expected, supported = bilinear_samples(original_photo, locations)
    expected[~supported] = 1
    np.testing.assert_allclose(image, expected, atol=1e-7)
    np.testing.assert_array_equal(valid, supported)
    assert result.diagnostics["rgb_modified"] is False
    assert result.diagnostics["annotation_inputs"] is False


def test_physical_quarter_turn_preserves_normal_search_convention():
    photo, _, prior = paper_fixture()
    first = refinement.refine_boundary_grid(photo, prior)
    rotated_prior = np.stack((prior[..., 1], photo.shape[1] - 1 - prior[..., 0]), axis=-1)
    second = refinement.refine_boundary_grid(np.rot90(photo), rotated_prior)
    expected = np.stack((first.xy[..., 1], photo.shape[1] - 1 - first.xy[..., 0]), axis=-1)
    assert first.diagnostics["status"] == second.diagnostics["status"] == "refined"
    np.testing.assert_allclose(second.xy, expected, atol=1e-6)


@pytest.mark.parametrize("kind", ["mirror", "collapse", "fold", "nonfinite"])
def test_invalid_input_geometry_is_rejected_before_rgb_search(kind):
    photo, _, prior = paper_fixture()
    if kind == "mirror":
        prior = prior[:, ::-1]
    elif kind == "collapse":
        prior[:] = 0
    elif kind == "fold":
        prior[4, 4] = prior[4, 2]
    else:
        prior[4, 4] = np.nan
    with pytest.raises(ValueError):
        refinement.refine_boundary_grid(photo, prior)


@pytest.mark.parametrize("kind", ["fold", "trust-region", "nonfinite", "photo-support"])
def test_unsafe_proposal_falls_back_instead_of_clipping_or_folding(monkeypatch, kind):
    photo = np.full((96, 96, 3), 0.9, dtype=np.float32)
    prior = rectangle_grid((0.5, 0.5, 12.5, 12.5), shape=(17, 17))
    indices = np.array([[0, 4], [4, 0]])
    targets = prior[indices[:, 0], indices[:, 1]] + 0.5
    sides = {name: {"coherent_observations": 1} for name in ("top", "left")}
    monkeypatch.setattr(
        refinement, "_coherent_observations", lambda *args: (indices, targets, sides)
    )
    displacement = np.zeros_like(prior)
    if kind == "fold":
        displacement[8, 8] = [-1, 0]
    elif kind == "trust-region":
        displacement[..., 0] = 10
    elif kind == "nonfinite":
        displacement[8, 8] = np.nan
    else:
        displacement[..., 0] = -1
    monkeypatch.setattr(refinement, "_extend_displacement", lambda *args: displacement)
    result = refinement.refine_boundary_grid(photo, prior)
    np.testing.assert_array_equal(result.xy, prior)
    assert result.diagnostics["status"] == "unchanged"
    expected_reason = {
        "fold": "Jacobian", "trust-region": "trust region",
        "nonfinite": "nonfinite", "photo-support": "supported source nodes",
    }[kind]
    assert expected_reason in result.diagnostics["reason"]


def test_cropped_photo_without_outside_measurements_is_conservative():
    photo = np.full((128, 128, 3), 0.9, dtype=np.float32)
    prior = rectangle_grid((0, 0, 127, 127))
    result = refinement.refine_boundary_grid(photo, prior)
    np.testing.assert_array_equal(result.xy, prior)
    assert result.diagnostics["constraint_count"] == 0


@pytest.mark.parametrize("settings", [
    {"search_fraction": 0}, {"sample_step_px": np.inf},
    {"minimum_run": 1}, {"minimum_sides": 5},
    {"minimum_jacobian_ratio": 2},
])
def test_invalid_configuration_is_not_silently_used(settings):
    with pytest.raises(ValueError):
        refinement.BoundaryRefinementConfig(**settings)


def test_probe_freezes_raw_xy_without_any_metadata_or_label_files(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from oneshotscan.data.io import write_rgb

    path = Path("scripts/probe_boundary_refinement.py")
    specification = importlib.util.spec_from_file_location("boundary_probe_test", path)
    probe = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(probe)
    monkeypatch.setattr(probe, "IDENTIFIERS", ("00000",))
    photo = np.full((128, 128, 3), 0.75, dtype=np.float32)
    grid = rectangle_grid((20, 20, 107, 107))
    data, grids, output = tmp_path / "data", tmp_path / "grids", tmp_path / "output"
    write_rgb(data / "img" / "00000.png", photo)
    grids.mkdir()
    np.savez_compressed(grids / "00000-grid.npz", xy=grid, aligned=np.full_like(grid, np.nan))
    arguments = SimpleNamespace(data=data, grids=grids, output=output)
    probe.freeze(arguments)
    assert (output / "freeze.json").exists()
    assert not (data / "metadata_sample").exists()
    assert not (data / "grid2d").exists()
    with np.load(output / "predictions" / "00000.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["baseline"], grid)
        np.testing.assert_array_equal(arrays["refined"], grid)
    # An incomplete fake fixture must not unlock even an attempted label read.
    with pytest.raises(ValueError, match="Complete frozen"):
        probe.score(arguments)
