import numpy as np
import pytest

from oneshotscan.geometry.straightening import (
    StraighteningConfig,
    StraightTrace,
    _bilinear_design,
    fit_straight_traces,
    invert_forward_grid,
    minimum_cell_jacobian,
    trace_tangent_field,
    unit_lattice,
)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((4, 2)),
        np.ones((8, 3)),
        np.full((8, 2), np.nan),
        np.full((8, 2), 0.5),
        np.linspace(-1, 1, 16).reshape(8, 2),
    ],
)
def test_invalid_trace_is_rejected(points):
    with pytest.raises(ValueError, match="finite unit-square"):
        StraightTrace(points)


@pytest.mark.parametrize(
    "changes",
    [
        {"grid_hw": (3, 9)},
        {"iterations": 0},
        {"smoothness": float("nan")},
        {"ridge": 0},
        {"maximum_displacement": 0.6},
    ],
)
def test_invalid_configuration_is_rejected(changes):
    with pytest.raises(ValueError, match="configuration"):
        StraighteningConfig(**changes)


def test_bilinear_design_reproduces_affine_coordinates_including_corners():
    random = np.random.default_rng(973)
    points = np.concatenate((random.random((80, 2)), unit_lattice(2, 2).reshape(-1, 2)))
    lattice = unit_lattice(9, 13)
    design = _bilinear_design(points, lattice.shape[:2])
    np.testing.assert_allclose(design @ lattice.reshape(-1, 2), points, atol=1e-15)
    np.testing.assert_allclose(design.sum(axis=1), 1, atol=1e-15)


def test_empty_and_already_straight_tilted_traces_preserve_identity():
    config = StraighteningConfig(grid_hw=(13, 17))
    empty, diagnostics = fit_straight_traces([], config)
    np.testing.assert_array_equal(empty, unit_lattice(13, 17))
    assert diagnostics["traces"] == 0

    horizontal = np.linspace(0.1, 0.9, 61)
    traces = [
        StraightTrace(np.stack((horizontal, 0.2 + 0.4 * horizontal), axis=1)),
        StraightTrace(np.stack((0.3 + 0.2 * horizontal, horizontal), axis=1)),
    ]
    fitted, diagnostics = fit_straight_traces(traces, config)
    np.testing.assert_allclose(fitted, empty, atol=1e-12)
    assert diagnostics["fitted_straightness_rms"] < 1e-12


def curved_traces():
    positions = np.linspace(0.08, 0.92, 65)
    traces = []

    for height in np.linspace(0.2, 0.8, 7):
        curve = height + 0.035 * np.sin(2 * np.pi * positions)
        traces.append(StraightTrace(np.stack((positions, curve), axis=1)))

    for width in np.linspace(0.2, 0.8, 5):
        curve = width + 0.025 * np.sin(2 * np.pi * positions)
        traces.append(StraightTrace(np.stack((curve, positions), axis=1)))

    return traces


def test_joint_arbitrary_direction_fit_reduces_curvature_and_keeps_complete_page():
    config = StraighteningConfig(
        grid_hw=(17, 17), smoothness=0.003, ridge=0.0005, robust_scale=0.03
    )
    fitted, diagnostics = fit_straight_traces(curved_traces(), config)
    identity = unit_lattice(17, 17)
    assert (
        diagnostics["fitted_straightness_rms"]
        < 0.25 * diagnostics["initial_straightness_rms"]
    )
    assert diagnostics["solver_converged"]
    assert minimum_cell_jacobian(fitted) > 0
    np.testing.assert_array_equal(fitted[[0, -1]], identity[[0, -1]])
    np.testing.assert_array_equal(fitted[:, [0, -1]], identity[:, [0, -1]])
    assert (
        np.linalg.norm(fitted - identity, axis=-1).max() <= config.maximum_displacement
    )

    # A ninety-degree rotation must give the corresponding rotated solution.
    rotated = [
        StraightTrace(np.stack((1 - trace.points[:, 1], trace.points[:, 0]), axis=1))
        for trace in curved_traces()
    ]
    rotated_fit, _ = fit_straight_traces(rotated, config)
    expected = np.stack((1 - fitted[..., 1], fitted[..., 0]), axis=-1)
    expected = np.rot90(expected, k=-1, axes=(0, 1))
    np.testing.assert_allclose(rotated_fit, expected, atol=2e-7)


def test_inverse_has_low_round_trip_error_and_preserves_edges():
    identity = unit_lattice(17, 13)
    forward = identity.copy()
    horizontal = identity[..., 0]
    vertical = identity[..., 1]
    envelope = np.sin(np.pi * horizontal) * np.sin(np.pi * vertical)
    forward[..., 0] += 0.025 * envelope
    forward[..., 1] += 0.04 * envelope
    inverse = invert_forward_grid(forward, (43, 37))
    mapped = _bilinear_design(
        inverse.reshape(-1, 2), forward.shape[:2]
    ) @ forward.reshape(-1, 2)
    np.testing.assert_allclose(mapped, unit_lattice(43, 37).reshape(-1, 2), atol=1e-8)
    np.testing.assert_allclose(
        inverse[[0, -1]], unit_lattice(43, 37)[[0, -1]], atol=1e-8
    )
    np.testing.assert_allclose(
        inverse[:, [0, -1]], unit_lattice(43, 37)[:, [0, -1]], atol=1e-8
    )

    with pytest.raises(RuntimeError, match="did not converge"):
        invert_forward_grid(forward, (43, 37), maximum_iterations=1)

    with pytest.raises(ValueError, match="orientation-preserving"):
        invert_forward_grid(forward[:, ::-1], (43, 37))


@pytest.mark.parametrize("angle", [0.0, 0.5, np.pi / 2, 2.4])
def test_tangent_tracing_handles_arbitrary_angles_and_sign_invariance(angle):
    height, width = 83, 101
    vertical, horizontal = np.mgrid[:height, :width]
    distance = -(horizontal - width / 2) * np.sin(angle) + (
        vertical - height / 2
    ) * np.cos(angle)
    confidence = 0.9 * np.exp(-0.5 * (distance / 2.5) ** 2)
    directions = np.broadcast_to(
        np.array([np.cos(2 * angle), np.sin(2 * angle)])[:, None, None],
        (2, height, width),
    )
    foreground = np.ones((height, width), dtype=bool)
    foreground[:, :8] = False
    traces = trace_tangent_field(directions, confidence, foreground, maximum_traces=8)
    assert traces
    assert sum(len(trace.points) for trace in traces) > 30

    for trace in traces:
        pixels = trace.points * np.array([width - 1, height - 1])
        fitted_distance = -(pixels[:, 0] - pixels[0, 0]) * np.sin(angle)
        fitted_distance += (pixels[:, 1] - pixels[0, 1]) * np.cos(angle)
        assert abs(fitted_distance).max() < 1e-6
        assert pixels[:, 0].min() >= 7.5

    opposite = np.broadcast_to(
        np.array([np.cos(2 * (angle + np.pi)), np.sin(2 * (angle + np.pi))])[
            :, None, None
        ],
        directions.shape,
    )
    opposite_traces = trace_tangent_field(
        opposite, confidence, foreground, maximum_traces=8
    )
    assert len(opposite_traces) == len(traces)

    for trace, alternative in zip(traces, opposite_traces, strict=True):
        np.testing.assert_allclose(trace.points, alternative.points, atol=1e-10)


def test_blank_or_ambiguous_field_does_not_produce_traces():
    foreground = np.ones((41, 51), dtype=bool)
    assert (
        trace_tangent_field(np.ones((2, 41, 51)), np.zeros((41, 51)), foreground) == []
    )
    assert (
        trace_tangent_field(np.zeros((2, 41, 51)), np.ones((41, 51)), foreground) == []
    )

    with pytest.raises(ValueError, match="tangent fields"):
        trace_tangent_field(
            np.zeros((2, 41, 51)), np.ones((41, 51)) * np.nan, foreground
        )
