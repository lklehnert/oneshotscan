import numpy as np
import pytest
from scipy.spatial import Delaunay

from oneshotscan.geometry.curve_mesh import (
    CurveMeshConfig,
    CurveMeshWarp,
    _barycentric_design,
    _membrane_and_mass,
    fit_curve_mesh,
)
from oneshotscan.geometry.straightening import (
    StraighteningConfig,
    StraightTrace,
    fit_straight_traces,
    unit_lattice,
)


def folded_curves():
    horizontal = np.linspace(0, 1, 97)
    crease = np.interp(horizontal, [0, 0.25, 0.5, 0.75, 1], [0, 0.075, 0, -0.075, 0])
    return [
        StraightTrace(
            np.column_stack((horizontal, level + crease * 4 * level * (1 - level)))
        )
        for level in np.linspace(0.15, 0.85, 9)
    ]


@pytest.mark.parametrize(
    "changes",
    [
        {"grid_hw": (3, 17)},
        {"iterations": 0},
        {"membrane": float("nan")},
        {"ridge": 0},
        {"maximum_displacement": 0.7},
        {"boundary": "crop"},
        {"direction": "arbitrary-guess"},
        {"maximum_vertices": 99},
        {"maximum_solver_iterations": True},
    ],
)
def test_invalid_mesh_configuration_is_rejected(changes):
    with pytest.raises(ValueError, match="configuration"):
        CurveMeshConfig(**changes)


def test_triangle_design_and_membrane_reproduce_affine_functions():
    triangulation = Delaunay(unit_lattice(7, 9).reshape(-1, 2))
    points = np.concatenate(
        (np.random.default_rng(817).random((100, 2)), unit_lattice(2, 2).reshape(-1, 2))
    )
    design = _barycentric_design(triangulation, points)
    values = triangulation.points @ np.array([[2.0, -0.3], [0.4, 3.0]]) + 0.1
    expected = points @ np.array([[2.0, -0.3], [0.4, 3.0]]) + 0.1
    np.testing.assert_allclose(design @ values, expected, atol=1e-14)
    np.testing.assert_allclose(design.sum(axis=1), 1, atol=1e-14)
    membrane, mass = _membrane_and_mass(triangulation)
    np.testing.assert_allclose(membrane @ np.ones(len(values)), 0, atol=1e-14)
    np.testing.assert_allclose(mass.sum(), 1, atol=1e-14)
    np.testing.assert_allclose(
        np.square(membrane @ triangulation.points[:, 0]).sum(), 1, atol=1e-14
    )


def test_empty_input_and_straight_tilted_curves_preserve_identity():
    config = CurveMeshConfig(grid_hw=(9, 11))
    warp, diagnostics = fit_curve_mesh([], config)
    assert diagnostics["traces"] == 0
    np.testing.assert_array_equal(warp.vertices, warp.mapped_vertices)
    np.testing.assert_allclose(
        warp.inverse_grid((23, 31)), unit_lattice(23, 31), atol=1e-14
    )
    horizontal = np.linspace(0.1, 0.9, 51)
    traces = [
        StraightTrace(np.column_stack((horizontal, 0.2 + 0.4 * horizontal))),
        StraightTrace(np.column_stack((0.3 + 0.2 * horizontal, horizontal))),
    ]
    fitted, diagnostics = fit_curve_mesh(traces, config)
    np.testing.assert_allclose(fitted.vertices, fitted.mapped_vertices, atol=1e-9)
    assert diagnostics["fitted_straightness"]["maximum"] < 1e-9
    assert diagnostics["absolute_geometry_identified"] is False


def test_whole_sharp_corner_curves_are_straightened_without_splitting():
    traces = folded_curves()
    warp, diagnostics = fit_curve_mesh(
        traces, CurveMeshConfig(direction="horizontal", boundary="fixed")
    )
    assert diagnostics["traces"] == len(traces)
    assert diagnostics["points"] == sum(len(trace.points) for trace in traces)
    assert diagnostics["fitted_straightness"]["rms"] < 0.001
    assert (
        diagnostics["fitted_straightness"]["rms"]
        < diagnostics["initial_straightness"]["rms"] / 20
    )
    assert diagnostics["minimum_relative_triangle_area"] > 1e-6
    assert diagnostics["solver_converged"]

    for trace in traces:
        transformed = warp.forward(trace.points)
        assert np.ptp(transformed[:, 1]) < 0.005

    # A paper fold changes the derivative, while positions remain continuous.
    epsilon = 1e-4
    center = np.array([[0.25, 0.575]])
    left = warp.forward(center - [epsilon, 0])
    middle = warp.forward(center)
    right = warp.forward(center + [epsilon, 0])
    derivative_change = (right - middle) / epsilon - (middle - left) / epsilon
    assert np.linalg.norm(derivative_change) > 0.05
    assert np.linalg.norm(right - left) < 0.001


@pytest.mark.parametrize("shape", [(41, 53), (53, 41)])
def test_inverse_retains_connectivity_and_complete_page(shape):
    warp, _ = fit_curve_mesh(
        folded_curves(), CurveMeshConfig(direction="horizontal", boundary="fixed")
    )
    inverse = warp.inverse_grid(shape)
    restored = warp.forward(inverse.reshape(-1, 2)).reshape(*shape, 2)
    np.testing.assert_allclose(restored, unit_lattice(*shape), atol=1e-7)
    np.testing.assert_allclose(inverse[0, :, 1], 0, atol=1e-12)
    np.testing.assert_allclose(inverse[-1, :, 1], 1, atol=1e-12)
    np.testing.assert_allclose(inverse[:, 0, 0], 0, atol=1e-12)
    np.testing.assert_allclose(inverse[:, -1, 0], 1, atol=1e-12)
    assert np.isfinite(inverse).all()


def test_sliding_boundary_can_correct_endpoint_positions_without_cropping():
    horizontal = np.linspace(0, 1, 65)
    traces = [
        StraightTrace(
            np.column_stack(
                (
                    horizontal,
                    level + 0.08 * (1 - 2 * horizontal) * np.sin(np.pi * level),
                )
            )
        )
        for level in np.linspace(0.15, 0.85, 7)
    ]
    fixed, fixed_diagnostics = fit_curve_mesh(
        traces, CurveMeshConfig(direction="horizontal", boundary="fixed")
    )
    sliding, diagnostics = fit_curve_mesh(
        traces, CurveMeshConfig(direction="horizontal", boundary="sliding")
    )
    assert (
        diagnostics["fitted_straightness"]["rms"]
        < fixed_diagnostics["fitted_straightness"]["rms"] / 10
    )
    assert diagnostics["fitted_straightness"]["rms"] < 0.001
    inverse = sliding.inverse_grid((37, 49))
    np.testing.assert_allclose(
        sliding.forward(inverse.reshape(-1, 2)),
        unit_lattice(37, 49).reshape(-1, 2),
        atol=1e-7,
    )
    assert (
        np.max(np.linalg.norm(sliding.mapped_vertices - sliding.vertices, axis=1))
        > 0.02
    )
    np.testing.assert_array_equal(
        fixed.forward([[0, 0], [1, 0], [0, 1], [1, 1]]),
        [[0, 0], [1, 0], [0, 1], [1, 1]],
    )


def test_current_smooth_fitter_and_new_mesh_use_the_same_kinked_curves():
    traces = folded_curves()
    _, old_diagnostics = fit_straight_traces(
        traces, StraighteningConfig(grid_hw=(25, 25), maximum_displacement=0.2)
    )
    _, diagnostics = fit_curve_mesh(
        traces, CurveMeshConfig(direction="unoriented", boundary="fixed")
    )
    assert (
        diagnostics["fitted_straightness"]["rms"]
        < old_diagnostics["fitted_straightness_rms"] / 5
    )


def test_unsupported_regions_and_incompatible_curves_are_not_reported_as_solved():
    horizontal = np.linspace(0, 1, 65)
    traces = [
        StraightTrace(np.column_stack((horizontal, 0.2 + 0.6 * horizontal))),
        StraightTrace(np.column_stack((horizontal, 0.8 - 0.6 * horizontal))),
    ]
    warp, diagnostics = fit_curve_mesh(
        traces, CurveMeshConfig(direction="horizontal", maximum_displacement=0.1)
    )
    assert diagnostics["fitted_straightness"]["rms"] > 0.01
    assert diagnostics["minimum_relative_triangle_area"] > 1e-6
    assert diagnostics["absolute_geometry_identified"] is False
    assert np.isfinite(warp.inverse_grid((21, 27))).all()


def test_invalid_geometry_and_excessive_input_are_rejected():
    triangulation = Delaunay(unit_lattice(5, 5).reshape(-1, 2))

    with pytest.raises(ValueError, match="orientation"):
        CurveMeshWarp(triangulation, 1 - triangulation.points[:, ::-1])

    shifted = triangulation.points * 0.8 + 0.1

    with pytest.raises(ValueError, match="boundary"):
        CurveMeshWarp(triangulation, shifted)

    with pytest.raises(ValueError, match="validated"):
        fit_curve_mesh([np.zeros((5, 2))])

    with pytest.raises(ValueError, match="vertex limit"):
        fit_curve_mesh(folded_curves(), CurveMeshConfig(maximum_vertices=100))

    warp, _ = fit_curve_mesh([])

    with pytest.raises(ValueError, match="output shape"):
        warp.inverse_grid((0, 10))

    with pytest.raises(ValueError, match="unit-square"):
        warp.forward([[float("nan"), 0.5]])
