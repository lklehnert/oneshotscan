from dataclasses import replace

import pytest


torch = pytest.importorskip("torch")

from oneshotscan.geometry.radiative_transfer import (
    DiffuseFacets,
    diffuse_form_factors,
    solve_diffuse_radiosity,
    triangular_facets,
)


def opposing_facets(device="cpu"):
    return DiffuseFacets(
        torch.tensor([[0, 0, 0], [0, 0, 1]], dtype=torch.float64, device=device),
        torch.tensor([[0, 0, 1], [0, 0, -1]], dtype=torch.float64, device=device),
        torch.tensor([0.1, 0.2], dtype=torch.float64, device=device),
    )


def pair_visibility(device="cpu"):
    return torch.tensor([[False, True], [True, False]], device=device)


def test_oriented_triangle_area_center_and_winding():
    vertices = torch.tensor([[0, 0, 0], [2, 0, 0], [0, 3, 0]], dtype=torch.float64)
    faces = torch.tensor([[0, 1, 2]])
    facets = triangular_facets(vertices, faces)
    torch.testing.assert_close(facets.centers, vertices.mean(dim=0, keepdim=True))
    torch.testing.assert_close(facets.areas, torch.tensor([3.0], dtype=torch.float64))
    torch.testing.assert_close(
        facets.normals, torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    )
    reversed_facets = triangular_facets(vertices, faces.flip(1))
    torch.testing.assert_close(reversed_facets.normals, -facets.normals)
    torch.testing.assert_close(reversed_facets.areas, facets.areas)


def test_centroid_kernel_matches_two_patch_formula_and_reciprocity():
    facets = opposing_facets()
    transport = diffuse_form_factors(facets, pair_visibility())
    expected = torch.tensor([[0.0, 0.2], [0.1, 0.0]], dtype=torch.float64) / torch.pi
    torch.testing.assert_close(transport, expected)
    weighted = facets.areas[:, None] * transport
    torch.testing.assert_close(weighted, weighted.T)


def test_transport_is_invariant_to_rigid_motion_and_global_length_scale():
    facets = opposing_facets()
    transport = diffuse_form_factors(facets, pair_visibility())
    rotation = torch.tensor([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=torch.float64)
    moved = DiffuseFacets(
        (facets.centers @ rotation.T) * 4 + 7,
        facets.normals @ rotation.T,
        facets.areas * 16,
    )
    torch.testing.assert_close(
        diffuse_form_factors(moved, pair_visibility()), transport
    )


def test_occluded_and_backfacing_pairs_exchange_no_radiance():
    facets = opposing_facets()
    hidden = torch.zeros((2, 2), dtype=torch.bool)
    assert not bool(diffuse_form_factors(facets, hidden).any())
    reversed_facets = replace(facets, normals=-facets.normals)
    assert not bool(diffuse_form_factors(reversed_facets, pair_visibility()).any())


def test_multiple_bounces_match_analytic_two_patch_solution_per_color():
    transport = diffuse_form_factors(opposing_facets(), pair_visibility())
    rho = torch.tensor([[0.3, 0.5, 0.9], [0.8, 0.4, 0.2]], dtype=torch.float64)
    incident = torch.tensor([[2.0, 3.0, 4.0], [0.1, 0.2, 0.3]], dtype=torch.float64)
    solution = solve_diffuse_radiosity(transport, rho, incident)
    direct = rho * incident
    first, second = transport[0, 1], transport[1, 0]
    denominator = 1 - rho[0] * rho[1] * first * second
    expected_first = (direct[0] + rho[0] * first * direct[1]) / denominator
    expected_second = (direct[1] + rho[1] * second * direct[0]) / denominator
    torch.testing.assert_close(solution, torch.stack((expected_first, expected_second)))
    torch.testing.assert_close(solution, rho * (incident + transport @ solution))

    iteration = direct.clone()

    for _ in range(30):
        iteration = rho * (incident + transport @ iteration)

    torch.testing.assert_close(solution, iteration)
    assert bool((solution >= direct).all())


def test_zero_reflectance_and_no_transport_have_expected_limits():
    transport = torch.zeros((2, 2), dtype=torch.float64)
    rho = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    incident = torch.tensor([[2.0], [3.0]], dtype=torch.float64)
    torch.testing.assert_close(
        solve_diffuse_radiosity(transport, rho, incident), rho * incident
    )


def test_radiosity_and_geometry_support_autograd():
    facets = opposing_facets()
    centers = facets.centers.clone().requires_grad_()
    rho = torch.full((2, 1), 0.7, dtype=torch.float64, requires_grad=True)
    incident = torch.tensor([[1.0], [0.4]], dtype=torch.float64, requires_grad=True)

    def evaluate(positions, reflectance, irradiance):
        moved = replace(facets, centers=positions)
        transport = diffuse_form_factors(moved, pair_visibility())
        return solve_diffuse_radiosity(transport, reflectance, irradiance)

    assert torch.autograd.gradcheck(evaluate, (centers, rho, incident))


@pytest.mark.parametrize("problem", ["energy", "negative", "diagonal", "contractive"])
def test_unphysical_transport_is_rejected_without_normalization(problem):
    transport = torch.tensor([[0.0, 0.1], [0.2, 0.0]], dtype=torch.float64)
    rho = torch.full((2, 1), 0.8, dtype=torch.float64)
    incident = torch.ones((2, 1), dtype=torch.float64)

    if problem == "energy":
        transport[0, 1] = 1.01
    elif problem == "negative":
        transport[0, 1] = -0.1
    elif problem == "diagonal":
        transport[0, 0] = 0.1
    else:
        transport[0, 1] = 1
        rho[0] = 1

    with pytest.raises(ValueError):
        solve_diffuse_radiosity(transport, rho, incident)


@pytest.mark.parametrize("problem", ["negative", "above_one", "nan", "shape", "dtype"])
def test_invalid_radiometric_arguments_are_rejected(problem):
    transport = torch.zeros((2, 2), dtype=torch.float64)
    rho = torch.full((2, 1), 0.8, dtype=torch.float64)
    incident = torch.ones((2, 1), dtype=torch.float64)

    if problem == "negative":
        incident[0] = -1
    elif problem == "above_one":
        rho[0] = 1.1
    elif problem == "nan":
        rho[0] = torch.nan
    elif problem == "shape":
        incident = incident[:1]
    else:
        incident = incident.float()

    with pytest.raises(ValueError):
        solve_diffuse_radiosity(transport, rho, incident)


@pytest.mark.parametrize("problem", ["diagonal", "asymmetry", "dtype", "shape"])
def test_visibility_must_be_explicit_and_physically_reciprocal(problem):
    visibility = pair_visibility()

    if problem == "diagonal":
        visibility[0, 0] = True
    elif problem == "asymmetry":
        visibility[0, 1] = False
    elif problem == "dtype":
        visibility = visibility.float()
    else:
        visibility = visibility[:1]

    with pytest.raises((TypeError, ValueError)):
        diffuse_form_factors(opposing_facets(), visibility)


@pytest.mark.parametrize("problem", ["normal", "area", "center", "dtype"])
def test_invalid_facets_are_rejected(problem):
    facets = opposing_facets()

    if problem == "normal":
        facets = replace(facets, normals=facets.normals * 2)
    elif problem == "area":
        facets = replace(facets, areas=-facets.areas)
    elif problem == "center":
        facets = replace(facets, centers=facets.centers[:1].expand(2, 3))
    else:
        facets = replace(facets, areas=facets.areas.float())

    with pytest.raises(ValueError):
        diffuse_form_factors(facets, pair_visibility())


def test_degenerate_triangle_is_rejected():
    vertices = torch.zeros((3, 3), dtype=torch.float64)

    with pytest.raises(ValueError, match="positive area"):
        triangular_facets(vertices, torch.tensor([[0, 1, 2]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_radiosity_matches_cpu_and_has_finite_geometry_gradients():
    facets = opposing_facets("cuda")
    centers = facets.centers.clone().requires_grad_()
    transport = diffuse_form_factors(
        replace(facets, centers=centers), pair_visibility("cuda")
    )
    rho = torch.full((2, 3), 0.7, dtype=torch.float64, device="cuda")
    incident = torch.ones((2, 3), dtype=torch.float64, device="cuda")
    result = solve_diffuse_radiosity(transport, rho, incident)
    cpu = solve_diffuse_radiosity(transport.cpu(), rho.cpu(), incident.cpu())
    torch.testing.assert_close(result.cpu(), cpu)
    result.sum().backward()
    assert centers.grad is not None
    assert bool(torch.isfinite(centers.grad).all())
    assert float(centers.grad.abs().max()) > 0
