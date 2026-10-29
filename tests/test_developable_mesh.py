"""Geometry and numerical controls for a non-learned triangulated sheet."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from oneshotscan.geometry.developable_mesh import (
    SheetMeshCamera,
    material_lattice,
    mesh_structure,
    triangular_surface,
)
from oneshotscan.geometry.mesh_fitting import (
    fit_isometric_sheet,
    material_trace_vertices,
    point_curve_squared,
    project_vertices,
    tensor_triangular_surface,
)
from oneshotscan.geometry.heuristic_evidence import PageEvidence
from oneshotscan.geometry.ribbon_geometry import StructuralTrace


def plane_camera(mesh_hw=(9, 7), *, tilted=True):
    uv = material_lattice(mesh_hw)
    height = 1.25
    vertices = np.dstack(
        (uv[..., 0] - 0.5, (uv[..., 1] - 0.5) * height, np.zeros(mesh_hw))
    )

    if tilted:
        rotation = cv2.Rodrigues(np.array([0.15, -0.2, 0.08]))[0]
        vertices = vertices @ rotation.T

    vertices += [0.01, -0.02, 2.5]
    return SheetMeshCamera(vertices, 600.0, height, (600, 800))


def diagonal_fold_camera(mesh_hw=(9, 9)):
    uv = material_lattice(mesh_hw)
    height = 1.25
    vertices = np.dstack(
        (uv[..., 0] - 0.5, (uv[..., 1] - 0.5) * height, np.zeros(mesh_hw))
    )
    anchor = np.array([-0.5, -height / 2, 0])
    axis = np.array([1.0, height, 0])
    axis /= np.linalg.norm(axis)
    rotation = cv2.Rodrigues(axis * 0.6)[0]
    folded = (vertices - anchor) @ rotation.T + anchor
    vertices = np.where((uv[..., 1] > uv[..., 0])[..., None], folded, vertices)
    vertices += [0.0, 0.0, 2.5]
    return SheetMeshCamera(vertices, 600.0, height, (600, 800))


def evidence_for_camera(camera):
    grid = camera.grid((65, 65))
    corners = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
    sides = (grid[0], grid[:, -1], grid[-1, ::-1], grid[::-1, 0])
    traces = []
    along = np.linspace(0.05, 0.95, 31)

    for level in (0.2, 0.4, 0.6, 0.8):
        uv = np.stack((along, np.full_like(along, level)), axis=-1)
        traces.append(StructuralTrace(camera.project(uv), 0.9, kind="paper-u"))

    for level in (0.3, 0.7):
        uv = np.stack((np.full_like(along, level), along), axis=-1)
        traces.append(StructuralTrace(camera.project(uv), 0.8, kind="paper-v"))

    return PageEvidence(
        corners=corners,
        sides=sides,
        contour=np.concatenate(sides),
        mask=np.ones(camera.image_hw, dtype=bool),
        traces=tuple(traces),
        diagnostics={"fixture": True},
    )


def test_triangle_topology_has_shared_edges_and_disk_euler_characteristic():
    faces, edges, hinges = mesh_structure((3, 4))
    assert faces.shape == (12, 3)
    assert edges.shape == (23, 2)
    assert hinges.shape == (13, 2)
    assert 12 - len(edges) + len(faces) == 1
    assert faces.max() == 11 and faces.min() == 0


def test_flat_sheet_matches_direct_perspective_projection_at_arbitrary_coordinates():
    camera = plane_camera()
    uv = np.random.default_rng(805).uniform(0, 1, (123, 2))
    world = np.column_stack(
        (uv[:, 0] - 0.5, (uv[:, 1] - 0.5) * camera.height, np.zeros(len(uv)))
    )
    rotation = cv2.Rodrigues(np.array([0.15, -0.2, 0.08]))[0]
    vertices = world @ rotation.T + [0.01, -0.02, 2.5]
    center = (np.asarray(camera.image_hw[::-1]) - 1) / 2
    expected = vertices[:, :2] / vertices[:, 2:] * camera.focal + center
    np.testing.assert_allclose(camera.project(uv), expected, rtol=0, atol=2e-13)
    np.testing.assert_allclose(camera.metric_errors(), 0, rtol=0, atol=2e-14)
    assert camera.topology()["positive_triangle_fraction"] == 1


def test_interpolation_uses_physical_triangles_instead_of_a_bilinear_cross_term():
    vertices = np.array(
        [
            [[0, 0, 2], [1, 0, 2]],
            [[0, 1, 3], [1, 1, 2]],
        ],
        dtype=float,
    )
    uv = np.array([[0.75, 0.25], [0.25, 0.75], [0.5, 0.5], [1, 1]])
    actual = triangular_surface(vertices, uv)
    expected = np.array([[0.75, 0.25, 2], [0.25, 0.75, 2.5], [0.5, 0.5, 2], [1, 1, 2]])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


def test_mesh_represents_a_non_axis_aligned_isometric_fold_and_exact_subdivision():
    camera = diagonal_fold_camera()
    assert camera.topology()["simple_boundary"] is True
    np.testing.assert_allclose(camera.metric_errors(), 0, rtol=0, atol=1e-14)
    refined = replace(camera, vertices=camera.surface(material_lattice((17, 17))))
    np.testing.assert_allclose(refined.metric_errors(), 0, rtol=0, atol=2e-14)
    uv = np.random.default_rng(19).uniform(0, 1, (77, 2))
    np.testing.assert_allclose(
        refined.project(uv), camera.project(uv), rtol=0, atol=2e-13
    )
    assert np.ptp(camera.vertices[..., 2], axis=0).max() > 0.1
    assert np.ptp(camera.vertices[..., 2], axis=1).max() > 0.1


def test_topology_rejects_flipped_material_orientation():
    camera = plane_camera()
    flipped = replace(camera, vertices=camera.vertices[:, ::-1])

    with pytest.raises(ValueError, match="foldover"):
        flipped.topology()


def test_simple_boundary_guard_rejects_global_overlap_with_local_positive_triangles():
    uv = material_lattice((9, 41))
    radius = 0.2 + 0.3 * uv[..., 1]
    angle = -3 * np.pi * uv[..., 0]
    vertices = np.dstack(
        (radius * np.cos(angle), radius * np.sin(angle), np.full(uv.shape[:2], 2.5))
    )
    camera = SheetMeshCamera(vertices, 600, 1, (600, 800))

    with pytest.raises(ValueError, match="crossing boundary"):
        camera.topology()


@pytest.mark.parametrize(
    "replacement",
    [
        {"focal": 0},
        {"height": -1},
        {"vertices": np.zeros((3, 3, 3))},
    ],
)
def test_invalid_camera_is_rejected(replacement):
    with pytest.raises(ValueError, match="finite positive-depth"):
        replace(plane_camera(), **replacement)


def test_torch_surface_matches_numpy_and_has_correct_piecewise_gradients():
    camera = diagonal_fold_camera((5, 5))
    vertices = torch.tensor(camera.vertices, dtype=torch.float64, requires_grad=True)
    uv = torch.tensor(
        [[0.17, 0.38], [0.68, 0.41]], dtype=torch.float64, requires_grad=True
    )
    actual = tensor_triangular_surface(vertices, uv)
    expected = camera.surface(uv.detach().numpy())
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=0, atol=1e-14)
    assert torch.autograd.gradcheck(
        tensor_triangular_surface, (vertices, uv), eps=1e-6, atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize("axis", [0, 1])
def test_material_trace_includes_actual_diagonal_intersections(axis):
    camera = diagonal_fold_camera()
    vertices = torch.tensor(camera.vertices, dtype=torch.float64)
    levels = torch.tensor([0.137, 0.62], dtype=torch.float64)
    surface = material_trace_vertices(vertices, levels, axis)
    center = torch.tensor((np.asarray(camera.image_hw[::-1]) - 1) / 2)
    curves = project_vertices(surface, camera.focal, center)
    along = np.linspace(0, 1, 501)
    points = []

    for level in levels.numpy():
        across = np.full_like(along, level)
        uv = np.stack((along, across) if axis == 0 else (across, along), axis=-1)
        points.append(camera.project(uv))

    residual = point_curve_squared(torch.tensor(np.stack(points)), curves)
    assert float(residual.max()) < 1e-20


def test_flat_camera_control_fits_without_supplied_focal_or_dimensions():
    camera = plane_camera((3, 3), tilted=False)
    evidence = evidence_for_camera(camera)
    fitted = fit_isometric_sheet(
        evidence,
        camera.image_hw,
        resolutions=((3, 3), (5, 5)),
        focal_scales=(1.4,),
        maximum_iterations=12,
    )
    material = material_lattice((31, 23))
    error = np.linalg.norm(
        fitted.camera.project(material) - camera.project(material), axis=-1
    )
    assert float(np.median(error)) < 0.1
    assert float(np.percentile(error, 95)) < 0.5
    assert fitted.diagnostics["uses_learned_weights"] is False
    assert fitted.diagnostics["uses_supplied_camera_intrinsics"] is False
    assert fitted.camera.topology()["positive_triangle_fraction"] == 1
    assert np.percentile(np.abs(fitted.camera.metric_errors()), 95) < 0.002


@pytest.mark.parametrize(
    "options",
    [
        {"maximum_iterations": 0},
        {"focal_scales": (0.1,)},
        {"resolutions": ((1, 5),)},
    ],
)
def test_invalid_optimizer_options_are_rejected(options):
    camera = plane_camera()

    with pytest.raises(ValueError):
        fit_isometric_sheet(evidence_for_camera(camera), camera.image_hw, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_classical_sheet_control_has_finite_valid_output():
    camera = plane_camera((3, 3), tilted=False)
    fitted = fit_isometric_sheet(
        evidence_for_camera(camera),
        camera.image_hw,
        resolutions=((3, 3),),
        focal_scales=(1.4,),
        maximum_iterations=3,
        device="cuda",
    )
    assert fitted.camera.topology()["positive_triangle_fraction"] == 1
    assert np.isfinite(fitted.camera.vertices).all()
