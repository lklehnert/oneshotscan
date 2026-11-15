"""Synthetic evidence and safety tests; no benchmark references or parameters."""

from dataclasses import replace

import numpy as np
import pytest

from research.raw_v3_physical import line_bundle as bundle
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.pipeline.raw_scan import render_raw, sample_grid


def identity_grid(shape=(45, 31), photo_hw=(600, 800)):
    return bundle.uv_lattice(shape) * [photo_hw[1] - 1, photo_hw[0] - 1]


def curved_ink_fixture(curvature=0.018, *, vertical=False):
    height, width = 600, 800
    uv = bundle.uv_lattice((height, width))
    coefficients = np.zeros(12)
    coefficients[0] = curvature
    forward_y = uv[..., 1] - bundle.field_values(uv, coefficients)
    ink = np.zeros((height, width))
    for row in np.linspace(0.12, 0.88, 12):
        distance = (forward_y - row) * (height - 1)
        ink = np.maximum(ink, np.exp(-0.5 * (distance / 1.6) ** 2))
    ink[:, :round(0.07 * width)] = 0
    ink[:, round(0.93 * width):] = 0
    # Break long rules into word-like groups without moving their line centers.
    ink[:, 190:205] *= 0.1
    ink[:, 420:435] *= 0.1
    photo = np.repeat((0.95 - 0.8 * ink)[..., None], 3, axis=-1).astype(np.float32)
    prior = identity_grid()
    truth_uv = bundle.backward_chart(bundle.uv_lattice(prior.shape[:2]), coefficients, 0,
                                     bundle.LineBundleConfig())
    truth = truth_uv * [width - 1, height - 1]
    if vertical:
        photo = np.transpose(photo, (1, 0, 2)).copy()
        prior = identity_grid(photo_hw=photo.shape[:2])
        truth = np.transpose(truth, (1, 0, 2))[..., ::-1]
        # Evaluate the transposed physical map on the same rectangular grid.
        truth = sample_grid(truth, bundle.uv_lattice(prior.shape[:2]))
    return photo, prior, truth


@pytest.mark.parametrize("vertical", [False, True])
def test_curved_observed_lines_improve_analytic_source_map(vertical):
    photo, prior, truth = curved_ink_fixture(vertical=vertical)
    result = bundle.refine_line_bundle(photo, prior, photo.shape[:2])
    assert result.diagnostics["status"] == "refined", result.diagnostics
    assert result.diagnostics["axes"][int(vertical)]["accepted"]
    before = np.linalg.norm(prior - truth, axis=-1)
    after = np.linalg.norm(result.xy - truth, axis=-1)
    assert np.median(after) < 0.65 * np.median(before)
    assert bundle.cell_jacobians(result.xy).min() > 0
    assert result.diagnostics["minimum_cell_jacobian_ratio"] >= 0.5
    assert np.array_equal(result.xy[0], prior[0])
    assert np.array_equal(result.xy[-1], prior[-1])
    assert np.array_equal(result.xy[:, 0], prior[:, 0])
    assert np.array_equal(result.xy[:, -1], prior[:, -1])


@pytest.mark.parametrize("kind", ["constant", "straight", "one-line", "noise"])
def test_no_or_ambiguous_evidence_retains_exact_map(kind):
    photo, prior, _ = curved_ink_fixture(curvature=0 if kind == "straight" else 0.018)
    if kind == "constant":
        photo[:] = 0.8
    elif kind == "one-line":
        photo[:270] = 0.95
        photo[320:] = 0.95
    elif kind == "noise":
        photo = np.random.default_rng(713).uniform(0.6, 0.9, photo.shape).astype(np.float32)
    result = bundle.refine_line_bundle(photo, prior, photo.shape[:2])
    assert result.diagnostics["status"] == "unchanged", result.diagnostics
    assert np.array_equal(result.xy, prior)
    assert result.diagnostics["reason"]


def test_source_and_grid_untouched_and_render_replays_original_pixels():
    photo, prior, _ = curved_ink_fixture()
    before_photo, before_prior = photo.copy(), prior.copy()
    result = bundle.refine_line_bundle(photo, prior, photo.shape[:2])
    rendered, valid = render_raw(photo, result.xy, (67, 53))
    source_xy = sample_grid(result.xy, bundle.uv_lattice((67, 53)))
    expected, supported = bilinear_samples(photo, source_xy)
    expected[~supported] = 1
    assert np.allclose(rendered, expected, atol=2e-6)
    assert np.array_equal(valid, supported)
    assert np.array_equal(photo, before_photo)
    assert np.array_equal(prior, before_prior)
    assert result.diagnostics["rgb_modified"] is False
    assert result.diagnostics["reference_inputs"] is False


def test_forward_field_inversion_and_coordinate_rotation():
    uv = bundle.uv_lattice((21, 19))
    coefficients = np.zeros(12)
    coefficients[0], coefficients[3] = 0.02, 0.004
    for turns in (0, 1, 2, 3):
        chart = bundle.backward_chart(uv, coefficients, turns, bundle.LineBundleConfig())
        oriented = bundle.rotate_uv(chart, turns)
        forward = oriented.copy()
        forward[..., 1] -= bundle.field_values(oriented, coefficients)
        assert np.allclose(bundle.rotate_uv(forward, -turns), uv, atol=4e-10)
        assert np.allclose(bundle.rotate_uv(bundle.rotate_uv(uv, turns), -turns), uv)


def test_held_out_whole_lines_reject_inconsistent_curvature():
    tracks = []
    x = np.linspace(0.05, 0.95, 37)
    for number, row in enumerate(np.linspace(0.1, 0.9, 12)):
        points = np.stack((x, np.full_like(x, row)), axis=-1)
        points[:, 1] += (-1) ** number * 0.02 * 4 * x * (1 - x)
        tracks.append(points)
    model, diagnostic = bundle.assess_axis(tuple(tracks), 1000, bundle.LineBundleConfig())
    assert model is None
    assert "cross-fit" in diagnostic["reason"]


def test_line_affine_nuisance_does_not_force_deskew_or_spacing():
    tracks = []
    x = np.linspace(0.05, 0.95, 37)
    for number, row in enumerate([0.10, 0.18, 0.29, 0.48, 0.72, 0.88]):
        tracks.append(np.stack((x, row + 0.01 * number * x), axis=-1))
    model, diagnostic = bundle.assess_axis(tuple(tracks), 1000, bundle.LineBundleConfig())
    assert model is None
    assert "already sufficiently straight" in diagnostic["reason"]


@pytest.mark.parametrize("unsafe", ["fold", "nonfinite", "lost-support"])
def test_unsafe_composition_has_exact_fallback(monkeypatch, unsafe):
    photo, prior, _ = curved_ink_fixture()
    original_sampler = bundle.sample_grid

    def corrupt(grid, uv):
        candidate = original_sampler(grid, uv)
        if unsafe == "fold":
            candidate[12, 14] = candidate[12, 12]
        elif unsafe == "nonfinite":
            candidate[12, 14] = np.nan
        else:
            candidate[1, 14, 1] = -1
        return candidate

    monkeypatch.setattr(bundle, "sample_grid", corrupt)
    result = bundle.refine_line_bundle(photo, prior, photo.shape[:2])
    assert result.diagnostics["status"] == "unchanged"
    assert np.array_equal(result.xy, prior)


@pytest.mark.parametrize("kind", ["nan", "mirrored", "folded"])
def test_invalid_initial_map_is_explicitly_rejected(kind):
    prior = identity_grid()
    if kind == "nan":
        prior[3, 3] = np.nan
    elif kind == "mirrored":
        prior = prior[:, ::-1]
    else:
        prior[3, 3] = prior[3, 1]
    with pytest.raises(ValueError):
        bundle.refine_line_bundle(np.ones((600, 800, 3)), prior, (600, 800))


@pytest.mark.parametrize("change", [{"ridge_penalty": 0}, {"minimum_lines": 4},
                                    {"analysis_long_edge": 8192},
                                    {"minimum_cell_jacobian_ratio": 1.1}])
def test_invalid_configuration_rejected(change):
    with pytest.raises(ValueError):
        replace(bundle.LineBundleConfig(), **change)


def load_probe():
    import importlib.util
    from pathlib import Path

    path = Path("scripts/probe_raw_v3_physical.py")
    spec = importlib.util.spec_from_file_location("probe_raw_v3_physical", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_freeze_uses_only_raw_map_and_no_references(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from oneshotscan.data.io import write_rgb

    probe = load_probe()
    photo = np.full((96, 128, 3), 0.8, dtype=np.float32)
    photo_path, map_path = tmp_path / "photo.png", tmp_path / "input.npz"
    write_rgb(photo_path, photo)
    np.savez_compressed(map_path, xy=identity_grid(photo_hw=photo.shape[:2]),
                        output_hw=photo.shape[:2], grid_alignment="endpoints",
                        aligned=np.full((45, 31, 2), np.nan))
    cases = [{"dataset": "uvdoc", "id": "fixture", "photo": str(photo_path),
              "input_map": str(map_path)}]
    monkeypatch.setattr(probe, "selected_cases", lambda: cases)
    output = tmp_path / "frozen"
    probe.freeze(SimpleNamespace(output=output))
    _, records = probe.verify_freeze(output)
    assert len(records) == 1
    assert records[0]["diagnostics"]["status"] == "unchanged"
    assert not (tmp_path / "metadata_sample").exists()


def test_incomplete_receipt_prevents_any_reference_access(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    probe = load_probe()
    (tmp_path / "freeze.json").write_text(json.dumps({"complete": False}))
    (tmp_path / "protocol.json").write_text("{}")
    (tmp_path / "predictions.json").write_text("[]")

    def forbidden(*args):
        raise AssertionError("References opened before complete prediction receipt")

    monkeypatch.setattr(probe, "dense_reference", forbidden)
    with pytest.raises(ValueError, match="frozen"):
        probe.score(SimpleNamespace(output=tmp_path))


def test_absent_baseline_is_frozen_as_retained_rejection(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from oneshotscan.data.io import write_rgb

    probe = load_probe()
    photo_path, missing_map = tmp_path / "photo.png", tmp_path / "absent.npz"
    write_rgb(photo_path, np.ones((96, 128, 3), dtype=np.float32))
    cases = [{"dataset": "warpdoc", "id": "missing-fixture", "photo": str(photo_path),
              "input_map": str(missing_map)}]
    monkeypatch.setattr(probe, "selected_cases", lambda: cases)
    output = tmp_path / "frozen"
    probe.freeze(SimpleNamespace(output=output))
    _, records = probe.verify_freeze(output)
    assert records[0]["input_map_sha256"] is None
    assert records[0]["diagnostics"]["status"] == "rejected-input-or-solve"
    with np.load(output / records[0]["prediction_file"], allow_pickle=False) as arrays:
        assert arrays["baseline"].size == arrays["refined"].size == 0


def test_spatial_tiles_are_fixed_by_baseline_domain_not_errors():
    from research.raw_v3_physical.fold_diagnostic import spatial_tiles

    uv = np.array([[0, 0], [1, 1], [0.5, 0.5], [0.9, 0.1], [-0.1, 0.4], [0.2, 0.2]])
    supported = np.array([True, True, True, True, True, False])
    assert np.array_equal(spatial_tiles(uv, supported), [0, 8, 4, 2, -1, -1])


def test_additional_fold_prediction_cannot_follow_new_scores(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from research.raw_v3_physical import fold_diagnostic

    (tmp_path / "report.json").write_text("{}")
    monkeypatch.setattr(fold_diagnostic, "verify_freeze", lambda path: ({}, []))
    with pytest.raises(ValueError, match="before any new scores"):
        fold_diagnostic.freeze(SimpleNamespace(main=tmp_path, output=tmp_path / "new-arm"))
    assert not (tmp_path / "new-arm").exists()


def test_excessive_shared_curve_is_not_forced_into_chart():
    tracks = []
    x = np.linspace(0.05, 0.95, 37)
    for row in np.linspace(0.12, 0.78, 12):
        points = np.stack((x, np.full_like(x, row)), axis=-1)
        points[:, 1] += 0.10 * 4 * x * (1 - x)
        tracks.append(points)
    model, diagnostic = bundle.assess_axis(tuple(tracks), 1000, bundle.LineBundleConfig())
    assert model is None
    assert "trust region" in diagnostic["reason"]


def test_support_guard_is_independent_of_the_jacobian_guard(monkeypatch):
    photo, prior, _ = curved_ink_fixture()
    original_sampler = bundle.sample_grid
    original_determinants = bundle.cell_jacobians(prior)

    def unsupported(grid, uv):
        candidate = original_sampler(grid, uv)
        candidate[1, 14, 1] = -1
        return candidate

    monkeypatch.setattr(bundle, "sample_grid", unsupported)
    monkeypatch.setattr(bundle, "cell_jacobians", lambda grid: original_determinants)
    result = bundle.refine_line_bundle(photo, prior, photo.shape[:2])
    assert result.diagnostics["status"] == "unchanged"
    assert "source-supported" in result.diagnostics["reason"]
    assert np.array_equal(result.xy, prior)
