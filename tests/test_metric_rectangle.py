from dataclasses import replace

import numpy as np
import pytest

from oneshotscan.geometry.metric_rectangle import (
    invert_metric_rectangle,
    log_metric_from_tensor,
    metric_stiffness,
    solve_metric_rectangle,
    tensor_from_log_metric,
)
from oneshotscan.geometry.spectral_metric import estimate_spectral_metric


def lattice(shape):
    v, u = np.meshgrid(
        np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij"
    )
    return np.stack((u, v), axis=-1)


def affine_example(shape=(11, 9), aspect=0.73):
    uv = lattice(shape)
    affine = np.array([[620.0, 82.0], [-47.0, 815.0]])
    source = uv @ affine.T + [91, 43]
    inverse = np.linalg.inv(affine)
    metric = inverse.T @ np.diag([aspect * aspect, 1.0]) @ inverse
    coefficients = np.broadcast_to(log_metric_from_tensor(metric), source.shape)
    return source, coefficients


@pytest.mark.parametrize("coefficients", [[0, 0], [1.4, -0.7], [-2.2, 1.1]])
def test_log_metric_round_trip(coefficients):
    tensor = tensor_from_log_metric(coefficients)
    np.testing.assert_allclose(np.linalg.det(tensor), 1, atol=1e-12)
    np.testing.assert_allclose(log_metric_from_tensor(tensor), coefficients, atol=1e-12)


def test_log_metric_ignores_local_isotropic_scale():
    coefficients = np.random.default_rng(1093).normal(0, 0.7, (7, 9, 2))
    tensor = tensor_from_log_metric(coefficients)
    scale = np.exp(np.random.default_rng(1094).normal(size=(7, 9)))
    np.testing.assert_allclose(
        log_metric_from_tensor(tensor * scale[..., None, None]),
        coefficients,
        atol=1e-12,
    )


@pytest.mark.parametrize("bad", [np.zeros((2, 3)), [np.nan, 0], [13, 0]])
def test_bad_log_metrics_rejected(bad):
    with pytest.raises(ValueError):
        tensor_from_log_metric(bad)


@pytest.mark.parametrize(
    "bad", [np.eye(3), [[1, 2], [0, 1]], [[1, 0], [0, 0]], [[1, 0], [0, -1]]]
)
def test_non_spd_metrics_rejected(bad):
    with pytest.raises(ValueError):
        log_metric_from_tensor(bad)


def test_stiffness_symmetry_and_constant_null_space():
    source, metric = affine_example()
    stiffness, _ = metric_stiffness(source, metric)
    np.testing.assert_allclose(stiffness.toarray(), stiffness.toarray().T, atol=1e-12)
    np.testing.assert_allclose(stiffness @ np.ones(stiffness.shape[0]), 0, atol=1e-12)


@pytest.mark.parametrize("aspect", [0.37, 0.73, 1.0, 1.6, 2.7])
def test_affine_metric_recovers_coordinates_and_inferred_aspect(aspect):
    source, metric = affine_example(aspect=aspect)
    result = solve_metric_rectangle(source, metric)
    np.testing.assert_allclose(
        result.material_uv, lattice(source.shape[:2]), atol=1e-10
    )
    assert result.aspect_ratio == pytest.approx(aspect, abs=1e-10)
    assert abs(result.diagnostics["energy_product_minus_one"]) < 1e-10
    assert result.diagnostics["nonpositive_material_triangles"] == 0
    assert result.diagnostics["free_node_maximum_residual"] < 1e-10


def test_inverse_map_preserves_complete_affine_domain_and_all_corners():
    source, metric = affine_example()
    result = solve_metric_rectangle(source, metric)
    mapped = invert_metric_rectangle(result, (27, 19))
    expected = lattice((27, 19)) @ np.array([[620.0, 82.0], [-47.0, 815.0]]).T + [
        91,
        43,
    ]
    assert mapped.supported.all()
    assert mapped.diagnostics["conflicting_output_nodes"] == 0
    np.testing.assert_allclose(mapped.source_xy, expected, atol=1e-8)


def curved_example(shape):
    uv = lattice(shape)
    u, v = np.moveaxis(uv, -1, 0)
    source = np.stack(
        (
            u + 0.1 * np.sin(np.pi * u) * np.sin(np.pi * v),
            v + 0.05 * np.sin(2 * np.pi * u) * np.sin(np.pi * v),
        ),
        axis=-1,
    )
    jacobian = np.empty((*u.shape, 2, 2))
    jacobian[..., 0, 0] = 1 + 0.1 * np.pi * np.cos(np.pi * u) * np.sin(np.pi * v)
    jacobian[..., 0, 1] = 0.1 * np.pi * np.sin(np.pi * u) * np.cos(np.pi * v)
    jacobian[..., 1, 0] = 0.1 * np.pi * np.cos(2 * np.pi * u) * np.sin(np.pi * v)
    jacobian[..., 1, 1] = 1 + 0.05 * np.pi * np.sin(2 * np.pi * u) * np.cos(np.pi * v)
    scale = np.diag([1200.0, 1600.0])
    source = source @ scale
    jacobian = scale @ jacobian
    inverse = np.linalg.inv(jacobian)
    metric = np.swapaxes(inverse, -1, -2) @ np.diag([0.73**2, 1.0]) @ inverse
    return source, log_metric_from_tensor(metric)


def test_curved_metric_solver_converges_under_refinement():
    errors = []
    expected, _ = curved_example((81, 61))

    for shape in ((17, 13), (49, 37)):
        source, metric = curved_example(shape)
        result = solve_metric_rectangle(source, metric)
        mapped = invert_metric_rectangle(result, (81, 61))
        assert mapped.supported.all()
        error = np.linalg.norm(mapped.source_xy - expected, axis=-1)
        errors.append(float(np.quantile(error, 0.95)))

    assert errors[1] < errors[0] / 4
    assert errors[1] < 2.0


@pytest.mark.parametrize("mode", ["reflection", "collapse", "shape", "nonfinite"])
def test_invalid_source_meshes_rejected(mode):
    source, metric = affine_example()

    if mode == "reflection":
        source[..., 0] *= -1
    elif mode == "collapse":
        source[1, 1] = source[0, 0]
    elif mode == "shape":
        metric = metric[:, :-1]
    else:
        source[1, 1, 0] = np.nan

    with pytest.raises(ValueError):
        solve_metric_rectangle(source, metric)


def test_folded_material_triangles_are_not_silently_filled():
    source, metric = affine_example((3, 4))
    result = solve_metric_rectangle(source, metric)
    folded = result.material_uv.copy()

    # Duplicate a positively oriented triangle at a different source location.
    # Moving only the center outside the square need not create an interior
    # overlap, so that construction cannot test ambiguity detection.
    folded[0, 2] = folded[0, 0]
    folded[0, 3] = folded[0, 1]
    folded[1, 3] = folded[1, 1]
    mapped = invert_metric_rectangle(replace(result, material_uv=folded), (31, 23))
    assert mapped.diagnostics["skipped_degenerate_material_triangles"] > 0
    assert mapped.diagnostics["conflicting_output_nodes"] > 0
    assert not mapped.supported.all()


@pytest.mark.parametrize("intensity", [0.0, 0.5, 1.0])
def test_blank_image_exposes_no_metric_evidence(intensity):
    result = estimate_spectral_metric(np.full((48, 64, 3), intensity, dtype=np.float32))
    np.testing.assert_allclose(result.log_metric, 0, atol=1e-10)
    np.testing.assert_allclose(result.confidence, 0, atol=1e-10)
    assert result.diagnostics["learned_parameters"] == 0


def periodic_photo():
    y, x = np.mgrid[:128, :144]
    texture = 0.5 + 0.2 * np.cos(2 * np.pi * x / 14) + 0.2 * np.cos(2 * np.pi * y / 7)
    return np.repeat(texture[..., None], 3, axis=-1).astype(np.float32)


def test_frequency_anisotropy_has_expected_orientation():
    result = estimate_spectral_metric(periodic_photo(), patch_sigma=12)
    interior = result.log_metric[24:-24, 24:-24]
    assert np.median(interior[..., 0]) < -0.2
    assert abs(np.median(interior[..., 1])) < 0.02
    assert np.median(result.confidence[24:-24, 24:-24]) > 0.5


def test_spectral_measurements_are_gain_invariant_without_clipping():
    image = periodic_photo()
    first = estimate_spectral_metric(image)
    second = estimate_spectral_metric(image * 0.7)
    np.testing.assert_allclose(first.log_metric, second.log_metric, atol=2e-6)


@pytest.mark.parametrize(
    "bad", [np.ones((10, 20, 3)), np.ones((32, 32)), -np.ones((32, 32, 3))]
)
def test_bad_spectral_images_rejected(bad):
    with pytest.raises(ValueError):
        estimate_spectral_metric(bad)
