import numpy as np
import pytest

from oneshotscan.geometry.cylinder_surface import (
    CORNER_UV,
    CylinderEvidence,
    cross_section,
    cylinder_residual,
    initial_parameters,
    invert_surface,
    normalized_photo,
    project_surface,
    source_photo,
)


def camera_parameters():
    parameters = np.zeros(16)
    parameters[:3] = [0.12, -0.16, 0.08]
    parameters[3:5] = [0.05, -0.03]
    parameters[5:8] = np.log([2.0, 1.4, 1.35])
    return parameters


def test_cross_section_has_unit_material_speed():
    angles = np.linspace(-0.6, 0.7, 9)
    material_u = np.linspace(0.01, 0.99, 71)
    position, tangent = cross_section(material_u, angles)
    epsilon = 1e-6
    above, _ = cross_section(material_u + epsilon, angles)
    below, _ = cross_section(material_u - epsilon, angles)
    np.testing.assert_allclose((above - below) / (2 * epsilon), tangent, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=-1), 1, atol=1e-12)
    assert position.shape == (71, 2)


def test_planar_cross_section_is_centered_and_exact():
    material_u = np.linspace(0, 1, 13)
    section, tangent = cross_section(material_u, np.zeros(9))
    np.testing.assert_allclose(section[:, 0], material_u - 0.5, atol=1e-12)
    np.testing.assert_allclose(section[:, 1], 0, atol=1e-12)
    np.testing.assert_allclose(tangent[:, 0], 1, atol=1e-12)


@pytest.mark.parametrize("curved", [False, True])
def test_forward_inverse_camera_consistency(curved):
    parameters = camera_parameters()

    if curved:
        parameters[8:] = np.array([-0.5, -0.3, -0.2, -0.1, 0.15, 0.25, 0.4, 0.55])

    y, x = np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 13), indexing="ij")
    target = np.stack((x, y), axis=-1)
    image, depth = project_surface(parameters, target)
    recovered, error, inverse_depth = invert_surface(parameters, image)
    np.testing.assert_allclose(recovered, target, atol=1e-10)
    np.testing.assert_allclose(error, 0, atol=1e-10)
    np.testing.assert_allclose(inverse_depth, depth, atol=1e-10)


def test_native_photo_normalization_roundtrips_rectangular_frames():
    points = np.array([[0, 0], [500, 1217], [1503, 1536]], dtype=float)
    np.testing.assert_allclose(
        source_photo(normalized_photo(points, (1600, 1512)), (1600, 1512)), points
    )


def test_planar_camera_initialization_recovers_known_corners():
    parameters = camera_parameters()
    projected, _ = project_surface(parameters, CORNER_UV)
    corners = source_photo(projected, (1600, 1512))
    recovered = initial_parameters(corners, (1600, 1512), np.exp(parameters[6]))
    actual, _ = project_surface(recovered, CORNER_UV)
    np.testing.assert_allclose(actual, projected, atol=2e-7)
    assert np.exp(recovered[7]) == pytest.approx(np.exp(parameters[7]), rel=1e-6)


def test_exact_geometry_satisfies_all_boundary_and_chain_constraints():
    parameters = camera_parameters()
    parameters[6] = np.log(1.2)
    corners, _ = project_surface(parameters, CORNER_UV)
    unit = np.linspace(0, 1, 21)
    sides = (
        np.stack((unit, unit * 0), axis=-1),
        np.stack((unit * 0 + 1, unit), axis=-1),
        np.stack((1 - unit, unit * 0 + 1), axis=-1),
        np.stack((unit * 0, 1 - unit), axis=-1),
    )
    side_pixels = tuple(
        source_photo(project_surface(parameters, side)[0], (1600, 1512))
        for side in sides
    )
    line = np.stack((unit * 0.8 + 0.1, unit * 0 + 0.4), axis=-1)
    chains = (
        {
            "axis": 1,
            "score": 1.0,
            "xy": source_photo(project_surface(parameters, line)[0], (1600, 1512)),
        },
    )
    evidence = CylinderEvidence(
        source_photo(corners, (1600, 1512)), side_pixels, chains, (1600, 1512)
    )
    residual = cylinder_residual(parameters, evidence)
    np.testing.assert_allclose(residual, 0, atol=1e-10)
