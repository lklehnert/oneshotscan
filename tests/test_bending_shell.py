import numpy as np
import pytest

from oneshotscan.geometry.bending_shell import (
    BendingTopology,
    fit_projection,
    project_vertices,
)


def curved_sheet(grid_hw=(7, 5)):
    v, u = np.meshgrid(
        np.linspace(0, 1, grid_hw[0]),
        np.linspace(0, 1, grid_hw[1]),
        indexing="ij",
    )
    return np.stack((u, v, 0.2 * np.sin(3 * u) + 0.1 * u * v), axis=-1)


@pytest.mark.parametrize("grid_hw", [(2, 2), (7, 5), (13, 9)])
def test_lengths_and_signed_bends_recover_a_complete_curved_sheet(grid_hw):
    topology = BendingTopology(grid_hw)
    code = topology.encode(curved_sheet(grid_hw))
    reconstructed, diagnostics = topology.reconstruct(
        code.shape_parameters, code.dihedral_radians
    )
    np.testing.assert_allclose(reconstructed, code.canonical_xyz, atol=2e-9)
    assert diagnostics["maximum_edge_closure_residual"] < 1e-9
    assert diagnostics["maximum_frame_connection_residual"] < 1e-9


def test_signed_bends_distinguish_a_sheet_from_its_reflection():
    topology = BendingTopology((7, 5))
    sheet = curved_sheet()
    reflected = sheet.copy()
    reflected[..., 2] *= -1
    first = topology.encode(sheet)
    second = topology.encode(reflected)
    np.testing.assert_allclose(first.shape_parameters, second.shape_parameters)
    np.testing.assert_allclose(first.dihedral_radians, -second.dihedral_radians)
    assert np.max(np.abs(first.dihedral_radians)) > 0.01


def test_rigid_motion_and_scale_leave_intrinsic_code_unchanged():
    topology = BendingTopology((7, 5))
    sheet = curved_sheet()
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    first = topology.encode(sheet)
    second = topology.encode(3 * sheet @ rotation + [4, 2, -1])
    np.testing.assert_allclose(
        first.shape_parameters, second.shape_parameters, atol=1e-12
    )
    np.testing.assert_allclose(
        first.dihedral_radians, second.dihedral_radians, atol=1e-12
    )
    np.testing.assert_allclose(first.canonical_xyz, second.canonical_xyz, atol=1e-12)


def test_projective_camera_fit_preserves_native_coordinate_units():
    topology = BendingTopology((7, 5))
    vertices = topology.encode(curved_sheet()).canonical_xyz
    camera = np.array([[300, 20, 15, 200], [10, 280, 70, 100], [0.1, 0.2, 0.3, 1]])
    expected, valid = project_vertices(vertices, camera)
    fitted = fit_projection(vertices, expected)
    actual, actual_valid = project_vertices(vertices, fitted)
    np.testing.assert_allclose(actual, expected, atol=1e-9)
    assert valid.all() and actual_valid.all()


def test_inconsistent_bends_report_a_nonzero_closure_residual():
    topology = BendingTopology((7, 5))
    code = topology.encode(curved_sheet())
    angles = code.dihedral_radians.copy()
    angles[len(angles) // 2] += 0.15
    vertices, diagnostics = topology.reconstruct(code.shape_parameters, angles)
    assert np.isfinite(vertices).all()
    assert diagnostics["maximum_frame_connection_residual"] > 0.01


@pytest.mark.parametrize("grid_hw", [(1, 3), (3.0, 4), (3,)])
def test_invalid_topology_is_rejected(grid_hw):
    with pytest.raises(ValueError):
        BendingTopology(grid_hw)


def test_degenerate_geometry_and_nonfinite_codes_are_rejected():
    topology = BendingTopology((7, 5))

    with pytest.raises(ValueError):
        topology.encode(np.zeros((7, 5, 3)))

    code = topology.encode(curved_sheet())
    angles = code.dihedral_radians.copy()
    angles[0] = np.nan

    with pytest.raises(ValueError):
        topology.reconstruct(code.shape_parameters, angles)
