"""Weight-free spring-hinge shell used to test a boundary-load hypothesis."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from oneshotscan.geometry.grid import GridSpec


@dataclass(frozen=True)
class ShellSettings:
    rows: int = 33
    cols: int = 25
    bending_ratio: float = 1e-6
    poisson_ratio: float = 0.3
    clamped_rings: int = 1
    iterations: int = 150
    body_mode: str = "zero"

    def __post_init__(self):
        integers = (self.rows, self.cols, self.clamped_rings, self.iterations)

        if (
            any(type(value) is not int for value in integers)
            or min(self.rows, self.cols) < 5
            or self.clamped_rings < 1
            or min(self.rows, self.cols) <= 2 * self.clamped_rings
            or self.iterations < 1
            or not np.isfinite(self.bending_ratio)
            or self.bending_ratio <= 0
            or not np.isfinite(self.poisson_ratio)
            or not 0 <= self.poisson_ratio < 0.5
            or self.body_mode not in {"zero", "initial-force-fit"}
        ):
            raise ValueError("Invalid clamped-shell settings")


def shell_connectivity(rows, cols):
    faces = GridSpec(rows, cols).triangles()
    incident = {}

    for face_index, face in enumerate(faces):
        for first, second in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0]),
        ):
            key = tuple(sorted((int(first), int(second))))
            incident.setdefault(key, []).append(face_index)

    hinges = []
    edges = []

    for edge, adjacent in incident.items():
        if len(adjacent) == 2:
            hinges.append(adjacent)
            edges.append(edge)
        elif len(adjacent) != 1:
            raise ValueError("The material sheet must be a manifold disk")

    return faces, np.asarray(hinges), np.asarray(edges)


class ClampedShell(nn.Module):
    """St Venant-Kirchhoff membrane and flat-rest normal-difference hinges.

    This is a discrete elastic approximation with a declared stiffness ratio.
    It excludes permanent creases, interior contacts and spatially varying body
    forces. The caller supplies boundary positions only for capacity diagnostics.
    """

    def __init__(self, height, settings=None, *, device="cpu", dtype=torch.float64):
        super().__init__()
        self.settings = settings or ShellSettings()

        if not np.isfinite(height) or height <= 0:
            raise ValueError("A positive unit-width material height is required")

        rows, cols = self.settings.rows, self.settings.cols
        uv = GridSpec(rows, cols).uv() * [1, height]
        material = np.column_stack((uv - [0.5, height / 2], np.zeros(len(uv))))
        faces, hinges, hinge_edges = shell_connectivity(rows, cols)
        triangle_uv = uv[faces]
        inverse = np.linalg.inv(
            np.stack(
                (
                    triangle_uv[:, 1] - triangle_uv[:, 0],
                    triangle_uv[:, 2] - triangle_uv[:, 0],
                ),
                axis=-1,
            )
        )
        area = np.abs(np.linalg.det(np.linalg.inv(inverse))) / 2
        edge_length_squared = np.sum(
            np.diff(uv[hinge_edges], axis=1)[:, 0] ** 2, axis=-1
        )
        hinge_weight = edge_length_squared / area[hinges].sum(axis=-1)
        mass = np.zeros(len(uv))

        for face, weight in zip(faces, area, strict=True):
            mass[face] += weight / 3

        free = np.zeros((rows, cols), dtype=bool)
        ring = self.settings.clamped_rings
        free[ring:-ring, ring:-ring] = True
        buffers = {
            "rest": material,
            "faces": faces,
            "hinges": hinges,
            "rest_inverse": inverse,
            "area": area,
            "hinge_weight": hinge_weight,
            "mass": mass,
            "free": free.ravel(),
        }

        for name, value in buffers.items():
            tensor = torch.as_tensor(value, device=device)

            if tensor.is_floating_point():
                tensor = tensor.to(dtype=dtype)

            self.register_buffer(name, tensor)

    def energy_terms(self, points):
        if points.shape != self.rest.shape:
            raise ValueError("The 3D shell vertices must match the material disk")

        triangles = points[self.faces]
        edges = torch.stack(
            (triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            dim=-1,
        )
        deformation = edges @ self.rest_inverse
        metric = deformation.transpose(-2, -1) @ deformation
        identity = torch.eye(2, dtype=points.dtype, device=points.device)
        strain = (metric - identity) / 2
        trace = strain.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        poisson = self.settings.poisson_ratio
        membrane_density = (
            (1 - poisson) * strain.square().sum(dim=(-1, -2)) + poisson * trace.square()
        ) / 2
        membrane = (self.area * membrane_density).sum()
        raw_normals = torch.linalg.cross(edges[..., 0], edges[..., 1], dim=-1)
        normals = raw_normals / raw_normals.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        normal_delta = normals[self.hinges[:, 0]] - normals[self.hinges[:, 1]]
        bending = (self.hinge_weight * normal_delta.square().sum(dim=-1)).sum() / 2
        return membrane, bending

    def energy(self, points):
        membrane, bending = self.energy_terms(points)
        return membrane + self.settings.bending_ratio * bending

    def initial_body_force(self, points):
        if self.settings.body_mode == "zero":
            return torch.zeros(3, dtype=points.dtype, device=points.device)

        state = points.detach().clone().requires_grad_(True)
        gradient = torch.autograd.grad(self.energy(state), state)[0]
        mass = self.mass[self.free, None]
        return (mass * gradient[self.free]).sum(dim=0) / mass.square().sum()

    def relax(self, target):
        """Start at the annotation with its boundary clamped; never fit an image.

        A converged local minimizer is one selected equilibrium branch. This
        procedure does not prove a global representation-error lower bound.
        """
        target = torch.as_tensor(target, device=self.rest.device, dtype=self.rest.dtype)

        if target.shape != self.rest.shape or not torch.isfinite(target).all():
            raise ValueError("Finite initial shell vertices are required")

        target = target.detach().clone()
        body_force = self.initial_body_force(target).detach()
        delta = nn.Parameter(torch.zeros_like(target))
        free = self.free[:, None].to(target.dtype)
        optimizer = torch.optim.LBFGS(
            [delta],
            lr=1.0,
            max_iter=self.settings.iterations,
            max_eval=self.settings.iterations * 2,
            tolerance_grad=1e-12,
            tolerance_change=1e-15,
            line_search_fn="strong_wolfe",
            history_size=30,
        )
        evaluations = 0

        def objective(points):
            work = (self.mass[:, None] * points * body_force).sum()
            return self.energy(points) - work

        def closure():
            nonlocal evaluations
            optimizer.zero_grad(set_to_none=True)
            value = objective(target + free * delta)

            if not torch.isfinite(value):
                raise ValueError("The elastic objective became nonfinite")

            value.backward()
            evaluations += 1
            return value

        initial_objective = float(objective(target).detach())
        optimizer.step(closure)
        result = (target + free * delta).detach().requires_grad_(True)
        final_objective = objective(result)
        final_gradient = torch.autograd.grad(final_objective, result)[0]
        membrane, bending = self.energy_terms(result)
        gradient = final_gradient[self.free]
        maximum_gradient = float(gradient.abs().max())
        initial_state = target.clone().requires_grad_(True)
        initial_gradient = torch.autograd.grad(objective(initial_state), initial_state)[
            0
        ]
        initial_gradient = initial_gradient[self.free]
        relative_residual = float(
            gradient.norm() / initial_gradient.norm().clamp_min(1e-15)
        )
        boundary_exact = bool(torch.equal(result[~self.free], target[~self.free]))

        if not boundary_exact:
            raise AssertionError("Clamped boundary positions changed")

        diagnostics = {
            "initial_objective": initial_objective,
            "final_objective": float(final_objective.detach()),
            "membrane_energy": float(membrane.detach()),
            "unweighted_bending_energy": float(bending.detach()),
            "body_force": body_force.cpu().tolist(),
            "initial_free_force_max_abs": float(initial_gradient.abs().max()),
            "final_free_force_max_abs": maximum_gradient,
            "relative_free_force_l2": relative_residual,
            "stationarity_tolerance": 1e-8,
            "stationarity_tolerance_met": maximum_gradient <= 1e-8,
            "evaluations": evaluations,
            "optimizer_iterations": int(optimizer.state[delta].get("n_iter", 0)),
            "clamped_vertices": int((~self.free).sum()),
            "clamped_boundary_bit_exact": boundary_exact,
            "branch_selection": "local energy descent initialized at target annotations",
            "global_error_lower_bound_established": False,
        }
        return result.detach().cpu().numpy(), diagnostics
