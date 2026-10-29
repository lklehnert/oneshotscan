"""RGB-only physical-sheet fitting guided by a learned candidate-distortion score."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.geometry.differentiable_ribbon import (
    nearest_curve_squared,
    project_ribbon,
    ribbon_parameters,
)
from oneshotscan.geometry.distortion_energy import patch_material_grid
from oneshotscan.geometry.flow_matching import normalized_source_xy
from oneshotscan.geometry.heuristic_evidence import extract_page_evidence, rgb_u8
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.resample import as_float_image, resample_bilinear_tiled
from oneshotscan.geometry.ribbon_geometry import RibbonCamera, fit_ribbon
from oneshotscan.pipeline.heuristic_scanner import (
    _output_shape,
    _predicted_footprint_coverage,
    _validate_projected_grid,
    classical_illumination,
)
from oneshotscan.pipeline.new_method_assets import load_new_method


def _camera_from_parameters(parameters, reference):
    values = parameters.detach().cpu().numpy().astype(float)
    return RibbonCamera(
        values[:3],
        np.r_[values[3:5], np.exp(values[5])],
        np.exp(values[6]) * max(reference.image_hw),
        np.exp(values[7]),
        np.r_[0.0, values[8:]],
        reference.image_hw,
    )


def _side_material(parameters, strips):
    along = torch.linspace(
        0, 1, strips + 1, device=parameters.device, dtype=parameters.dtype
    )
    return [
        torch.stack((along, torch.zeros_like(along)), dim=-1),
        parameters.new_tensor([[1, 0], [1, 1]]),
        torch.stack((along, torch.ones_like(along)), dim=-1),
        parameters.new_tensor([[0, 0], [0, 1]]),
    ]


def _boundary_squared(parameters, camera, sides):
    distances = []

    for uv, observed in zip(
        _side_material(parameters, len(camera.angles)), sides, strict=True
    ):
        curve, _ = project_ribbon(
            parameters, uv, camera.image_hw, strips=len(camera.angles)
        )
        distances.append(nearest_curve_squared(observed, curve))

    return torch.cat(distances)


def _candidate_patches(photo, parameters, material, camera):
    projected, depth = project_ribbon(
        parameters, material, camera.image_hw, strips=len(camera.angles)
    )
    grid = normalized_source_xy(projected, camera.image_hw)
    supported = ((grid >= -1) & (grid <= 1)).all(dim=-1) & (depth > 0.02)
    patches = F.grid_sample(
        photo.expand(len(grid), -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return patches, supported.float().mean(dim=(-2, -1)), depth


def optimize_ribbon_energy(
    model, photo, camera, evidence, *, steps=80, learning_rate=0.03
):
    """Optimize a bounded physical model and verify it on separate RGB patches."""
    if type(steps) is not int or steps < 1 or not 0 < learning_rate < 1:
        raise ValueError(
            "Energy fitting needs positive steps and a bounded learning rate"
        )

    device = next(model.parameters()).device
    model.eval().requires_grad_(False)
    source = as_float_image(photo, copy=False)
    tensor = torch.from_numpy(source.transpose(2, 0, 1).copy())[None].to(device)
    initial = ribbon_parameters(camera, device=device)
    axis_v = torch.linspace(0.18, 0.82, 6, device=device)
    axis_u = torch.linspace(0.18, 0.82, 7, device=device)
    v, u = torch.meshgrid(axis_v, axis_u, indexing="ij")
    centers = torch.stack((u, v), dim=-1).reshape(1, -1, 2)
    identity = torch.eye(2, device=device)[None, None].expand(
        1, centers.shape[1], -1, -1
    )
    material = patch_material_grid(centers, identity, side=64, span=0.18)[0]
    sides = []

    for side in evidence.sides:
        selected = np.linspace(0, len(side) - 1, min(48, len(side))).round().astype(int)
        sides.append(
            torch.as_tensor(side[selected], device=device, dtype=torch.float32)
        )

    with torch.no_grad():
        initial_patches, initial_support, _ = _candidate_patches(
            tensor, initial, material, camera
        )
        initial_scores = model(initial_patches)
        textured = initial_patches.std(dim=(-3, -2, -1)) >= 0.025
        eligible = textured & (initial_support >= 0.995)
        initial_boundary = _boundary_squared(initial, camera, sides).sqrt()

    row, column = torch.meshgrid(
        torch.arange(6, device=device), torch.arange(7, device=device), indexing="ij"
    )
    fitting = eligible & (((row + column).flatten() % 2) == 0)
    held_out = eligible & ~fitting
    diagnostics = {
        "patch_centers_material_uv": centers[0].cpu().tolist(),
        "initial_patch_scores": initial_scores.cpu().tolist(),
        "fit_patch_count": int(fitting.sum()),
        "held_out_patch_count": int(held_out.sum()),
        "initial_boundary_p95_px": float(torch.quantile(initial_boundary, 0.95)),
        "objective": "candidate patch score plus observed boundary and corner residuals",
        "initialization": "new classical RGB contour/trace ribbon fit",
        "uses_old_coarse_geometry": False,
        "optimizer_steps_requested": steps,
        "used_update": False,
    }

    if fitting.sum() < 4 or held_out.sum() < 4:
        diagnostics["decision"] = (
            "insufficient separate textured fitting and held-out patches"
        )
        return camera, diagnostics

    trust = initial.new_tensor(
        [0.04] * 3 + [0.01] * 2 + [0.03, 0.04, 0.04] + [0.2] * (len(camera.angles) - 1)
    )
    delta = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    corner_uv = initial.new_tensor([[0, 0], [1, 0], [1, 1], [0, 1]])
    observed_corners = initial.new_tensor(evidence.corners)
    history = []

    for index in range(steps):
        current = initial + delta.tanh() * trust
        patches, support, depth = _candidate_patches(tensor, current, material, camera)
        scores = model(patches)
        boundary = _boundary_squared(current, camera, sides)
        projected_corners, _ = project_ribbon(
            current, corner_uv, camera.image_hw, strips=len(camera.angles)
        )
        boundary_loss = ((1 + boundary / 6.25).sqrt() - 1).mean() * 6.25
        corner_loss = F.smooth_l1_loss(projected_corners, observed_corners, beta=2.5)
        depth_loss = (0.02 - depth).clamp_min(0).square().mean() * 1000
        objective = scores[fitting].mean() + 0.02 * (boundary_loss + corner_loss)
        objective = objective + depth_loss + delta.square().mean() * 0.001

        if not torch.isfinite(objective):
            diagnostics["decision"] = (
                "nonfinite candidate objective; initial geometry retained"
            )
            return camera, diagnostics

        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_([delta], 1.0)

        if not torch.isfinite(norm):
            diagnostics["decision"] = (
                "nonfinite candidate gradient; initial geometry retained"
            )
            return camera, diagnostics

        optimizer.step()

        if index == 0 or (index + 1) % 10 == 0 or index + 1 == steps:
            history.append(
                {
                    "step": index + 1,
                    "objective": float(objective.detach()),
                    "fitting_energy": float(scores[fitting].detach().mean()),
                    "boundary_median_px": float(boundary.detach().sqrt().median()),
                    "minimum_patch_support": float(
                        support[fitting | held_out].detach().min()
                    ),
                }
            )

    with torch.no_grad():
        parameters = initial + delta.tanh() * trust
        candidate = _camera_from_parameters(parameters, camera)
        patches, support, depth = _candidate_patches(
            tensor, parameters, material, camera
        )
        final_scores = model(patches)
        final_boundary = _boundary_squared(parameters, camera, sides).sqrt()
        fitting_initial = float(initial_scores[fitting].mean())
        fitting_final = float(final_scores[fitting].mean())
        held_initial = float(initial_scores[held_out].mean())
        held_final = float(final_scores[held_out].mean())
        boundary_initial = float(torch.quantile(initial_boundary, 0.95))
        boundary_final = float(torch.quantile(final_boundary, 0.95))
        support_ok = bool((support[fitting | held_out] >= 0.995).all())
        depth_ok = bool((depth > 0.02).all())

    try:
        _validate_projected_grid(candidate)
        topology_ok = True
    except ValueError:
        topology_ok = False

    keep = (
        fitting_final <= fitting_initial
        and held_final < held_initial - 0.001
        and boundary_final <= boundary_initial + 0.5
        and support_ok
        and depth_ok
        and topology_ok
    )
    diagnostics.update(
        {
            "used_update": keep,
            "decision": (
                "candidate passed RGB-only safeguards"
                if keep
                else "initial geometry retained by RGB-only safeguards"
            ),
            "fitting_energy_initial": fitting_initial,
            "fitting_energy_final": fitting_final,
            "held_out_energy_initial": held_initial,
            "held_out_energy_final": held_final,
            "final_boundary_p95_px": boundary_final,
            "final_patch_scores": final_scores.cpu().tolist(),
            "support_guard": support_ok,
            "depth_guard": depth_ok,
            "topology_guard": topology_ok,
            "optimizer_history": history,
            "trust_region": trust.cpu().tolist(),
            "inference_uses_geometry_labels": False,
        }
    )
    return candidate if keep else camera, diagnostics


def render_ribbon_result(photo, camera, evidence, *, diagnostics):
    source = as_float_image(photo, copy=False)
    _validate_projected_grid(camera)
    output_hw = _output_shape(camera, 4000)
    coordinates = camera.grid(output_hw).astype(np.float32)
    valid = (
        (coordinates[..., 0] >= 0)
        & (coordinates[..., 0] <= source.shape[1] - 1)
        & (coordinates[..., 1] >= 0)
        & (coordinates[..., 1] <= source.shape[0] - 1)
    )
    details = {
        "predicted_mask_footprint_coverage": _predicted_footprint_coverage(
            camera, evidence
        ),
        "full_page_extent": "all four detected sides; analytic physical-sheet projection",
    }
    support = np.ones(output_hw, dtype=np.float32)
    backward = BackwardMap(
        coordinates, valid, support, details, source_mask=evidence.mask
    )
    sampled = resample_bilinear_tiled(source, backward)
    backward = BackwardMap(
        coordinates, sampled.valid, support, details, source_mask=evidence.mask
    )
    illumination, corrected = classical_illumination(sampled.image, sampled.valid)
    return {
        "grid": {"xy": camera.grid((177, 121)), "diagnostics": diagnostics},
        "boundary": {"mask": evidence.mask},
        "aspect": {"width_over_height": float(1 / camera.height)},
        "restoration": SimpleNamespace(
            backward=backward,
            result=sampled,
            illumination=illumination,
            corrected=corrected,
        ),
        "diagnostics": diagnostics,
    }


class EnergyGeometryScanner:
    def __init__(self, checkpoint, *, device="cpu", steps=80):
        self.model, self.receipt = load_new_method(
            checkpoint, method="distortion-energy", device=device
        )
        self.steps = steps
        self.model_hashes = {"distortion_energy": self.receipt["checkpoint_sha256"]}

    def scan(self, photo):
        started = perf_counter()
        evidence = extract_page_evidence(rgb_u8(photo), maximum_edge=1400)
        fit = fit_ribbon(
            evidence.corners, evidence.sides, evidence.traces, photo.shape[:2]
        )
        _validate_projected_grid(fit.camera)
        camera, optimization = optimize_ribbon_energy(
            self.model, photo, fit.camera, evidence, steps=self.steps
        )
        diagnostics = {
            "method": "learned candidate-distortion score with physical-sheet optimization",
            "checkpoint": self.receipt,
            "heuristic_evidence": evidence.diagnostics,
            "initial_physical_fit": fit.diagnostics,
            "energy_optimization": optimization,
            "surface_limit": "one family of parallel folds",
            "score_limit": "font, illustration and layout priors can bias learned distortion scores",
        }
        result = render_ribbon_result(photo, camera, evidence, diagnostics=diagnostics)
        result["diagnostics"]["timing_ms"] = {
            "geometry_total": (perf_counter() - started) * 1000
        }
        return result
