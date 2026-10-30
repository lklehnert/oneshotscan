"""Diffuse patch radiometry for inverse-image-formation experiments.

Inputs describe synthetic or annotated diagnostic geometry. Scanner inference
would have to infer its own geometry and lighting from RGB. These functions do
not flatten a surface, supply camera calibration or predict document content.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DiffuseFacets:
    centers: torch.Tensor
    normals: torch.Tensor
    areas: torch.Tensor


def _finite_float(value, name, *, dimensions):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")

    if value.ndim != dimensions or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} has invalid dimensions or nonfinite values")


def _same_runtime(reference, other, name):
    if reference.device != other.device or reference.dtype != other.dtype:
        raise ValueError(f"{name} must match the tensor device and dtype")


def triangular_facets(vertices, faces):
    """Compute oriented triangle centers, unit normals and physical areas."""
    _finite_float(vertices, "Vertices", dimensions=2)

    if vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError("Vertices must have shape N by 3 with N at least three")

    if not isinstance(faces, torch.Tensor) or faces.dtype != torch.int64:
        raise TypeError("Faces must be an int64 tensor")

    if faces.device != vertices.device or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Faces must have shape M by 3 on the vertex device")

    if (
        not len(faces)
        or bool((faces < 0).any())
        or bool((faces >= len(vertices)).any())
    ):
        raise ValueError("Faces must contain valid vertex indices")

    triangles = vertices[faces]
    cross = torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    double_area = torch.linalg.vector_norm(cross, dim=-1)

    if bool((double_area <= torch.finfo(vertices.dtype).tiny).any()):
        raise ValueError("Every triangle must have positive area")

    return DiffuseFacets(
        triangles.mean(dim=1), cross / double_area[:, None], double_area / 2
    )


def diffuse_form_factors(facets, visibility):
    """Return centroid-quadrature transport from emitter j to receiver i.

    Visibility is an explicit symmetric Boolean matrix. This function does not
    trace rays. Centroid quadrature is approximate; large or nearby patches may
    need subdivision. Energy-invalid matrices are rejected by the radiosity
    solver instead of being normalized to hide quadrature errors.
    """
    centers, normals, areas = facets.centers, facets.normals, facets.areas
    _finite_float(centers, "Facet centers", dimensions=2)
    _finite_float(normals, "Facet normals", dimensions=2)
    _finite_float(areas, "Facet areas", dimensions=1)
    count = len(centers)

    if centers.shape != (count, 3) or normals.shape != centers.shape or count < 1:
        raise ValueError("Facet centers and normals must have shape N by 3")

    if areas.shape != (count,):
        raise ValueError("Facet areas must have shape N")

    _same_runtime(centers, normals, "Normals")
    _same_runtime(centers, areas, "Areas")

    if bool((areas <= 0).any()):
        raise ValueError("Facet areas must be positive")

    tolerance = 64 * torch.finfo(centers.dtype).eps
    lengths = torch.linalg.vector_norm(normals, dim=-1)

    if not bool(torch.allclose(lengths, torch.ones_like(lengths), atol=tolerance)):
        raise ValueError("Facet normals must have unit length")

    if not isinstance(visibility, torch.Tensor) or visibility.dtype != torch.bool:
        raise TypeError("Visibility must be a Boolean tensor")

    if visibility.device != centers.device or visibility.shape != (count, count):
        raise ValueError("Visibility must have shape N by N on the geometry device")

    if bool(visibility.diagonal().any()) or not bool(
        torch.equal(visibility, visibility.T)
    ):
        raise ValueError("Visibility must be symmetric with an invalid diagonal")

    displacement = centers[None, :, :] - centers[:, None, :]
    distance_squared = displacement.square().sum(dim=-1)
    diagonal = torch.eye(count, dtype=torch.bool, device=centers.device)

    if bool(((distance_squared <= 0) & ~diagonal).any()):
        raise ValueError("Distinct facets must have distinct centers")

    safe_distance_squared = torch.where(
        diagonal, torch.ones_like(distance_squared), distance_squared
    )
    direction = displacement / safe_distance_squared.sqrt()[..., None]
    receiver_cosine = (normals[:, None, :] * direction).sum(dim=-1).clamp_min(0)
    emitter_cosine = -(normals[None, :, :] * direction).sum(dim=-1)
    kernel = receiver_cosine * emitter_cosine.clamp_min(0)
    kernel = kernel * areas[None, :] / (torch.pi * safe_distance_squared)
    return torch.where(visibility, kernel, torch.zeros_like(kernel))


def solve_diffuse_radiosity(transport, reflectance, incident_irradiance):
    """Solve B = rho * (D + F @ B) independently for each color channel.

    Values are linear radiometric quantities. Encoded RGB compositions require
    a separate observation model and cannot be passed off as physical radiance.
    The transport matrix must conserve energy and the system must be strictly
    contractive. No damping or silent clipping changes the supplied physics.
    """
    _finite_float(transport, "Transport", dimensions=2)
    _finite_float(reflectance, "Reflectance", dimensions=2)
    _finite_float(incident_irradiance, "Incident irradiance", dimensions=2)
    count = len(transport)

    if transport.shape != (count, count) or count < 1:
        raise ValueError("Transport must be a nonempty square matrix")

    if reflectance.shape != incident_irradiance.shape or reflectance.shape[0] != count:
        raise ValueError("Reflectance and irradiance must have matching N by C shapes")

    if reflectance.shape[1] < 1:
        raise ValueError("At least one radiometric channel is required")

    _same_runtime(transport, reflectance, "Reflectance")
    _same_runtime(transport, incident_irradiance, "Incident irradiance")

    if bool((transport < 0).any()) or bool((transport.diagonal() != 0).any()):
        raise ValueError("Transport must be nonnegative with a zero diagonal")

    if bool(((reflectance < 0) | (reflectance > 1)).any()):
        raise ValueError("Diffuse reflectance must lie in [0, 1]")

    if bool((incident_irradiance < 0).any()):
        raise ValueError("Incident irradiance must be nonnegative")

    tolerance = 64 * torch.finfo(transport.dtype).eps
    row_sum = transport.sum(dim=1)

    if bool((row_sum > 1 + tolerance).any()):
        raise ValueError("Transport violates the energy-conservation row bound")

    contraction = reflectance * row_sum[:, None]

    if bool((contraction >= 1).any()):
        raise ValueError("Radiosity requires a strictly contractive system")

    reflected_transport = reflectance.T[:, :, None] * transport[None, :, :]
    identity = torch.eye(count, dtype=transport.dtype, device=transport.device)
    direct_exitance = (reflectance * incident_irradiance).T
    solution = torch.linalg.solve(
        identity[None, :, :] - reflected_transport, direct_exitance[..., None]
    )
    return solution[..., 0].T
