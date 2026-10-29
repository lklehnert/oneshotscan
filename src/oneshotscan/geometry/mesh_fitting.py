"""Per-photograph isometric mesh fitting with autodifferentiation, without ML."""

from dataclasses import dataclass
import math
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from oneshotscan.geometry.developable_mesh import (
    SheetMeshCamera,
    material_lattice,
    mesh_structure,
)


def tensor_triangular_surface(vertices, uv):
    """Match the NumPy triangle convention while retaining coordinate gradients."""
    rows, columns = vertices.shape[:2]
    scale = uv.new_tensor([columns - 1, rows - 1])
    position = uv * scale
    limit = torch.tensor([columns - 2, rows - 2], device=uv.device)
    origin = torch.minimum(position.floor().long(), limit)
    fraction = position - origin
    column, row = origin[..., 0], origin[..., 1]
    u, v = fraction[..., :1], fraction[..., 1:]
    top_left = vertices[row, column]
    top_right = vertices[row, column + 1]
    bottom_left = vertices[row + 1, column]
    bottom_right = vertices[row + 1, column + 1]
    first = top_left * (1 - u) + top_right * (u - v) + bottom_right * v
    second = top_left * (1 - v) + bottom_right * u + bottom_left * (v - u)
    return torch.where(u >= v, first, second)


def project_vertices(vertices, focal, center):
    return vertices[..., :2] / vertices[..., 2:] * focal + center


def material_trace_vertices(vertices, levels, axis):
    """Include each actual diagonal crossing of a straight material-space trace."""
    rows, columns = vertices.shape[:2]
    along_count = columns if axis == 0 else rows
    across_count = rows if axis == 0 else columns
    across_fraction = (levels * (across_count - 1)).remainder(1)
    nodes = torch.arange(
        along_count - 1, dtype=vertices.dtype, device=vertices.device
    ) / (along_count - 1)
    nodes = nodes[None].expand(len(levels), -1)
    intersections = nodes + across_fraction[:, None] / (along_count - 1)
    along = torch.stack((nodes, intersections), dim=-1).flatten(1)
    along = torch.cat((along, torch.ones_like(levels[:, None])), dim=-1)
    across = levels[:, None].expand_as(along)
    uv = (
        torch.stack((along, across), dim=-1)
        if axis == 0
        else torch.stack((across, along), dim=-1)
    )
    return tensor_triangular_surface(vertices, uv)


def point_curve_squared(points, curves):
    starts = curves[:, :-1]
    direction = curves[:, 1:] - starts
    difference = points[:, :, None] - starts[:, None]
    denominator = direction.square().sum(-1).clamp_min(1e-16)
    fraction = (difference * direction[:, None]).sum(-1) / denominator[:, None]
    residual = difference - fraction.clamp(0, 1)[..., None] * direction[:, None]
    return residual.square().sum(-1).amin(-1)


def relative_metric_strain(vertices, material, edges, height):
    flattened = vertices.reshape(-1, 3)
    delta = flattened[edges[:, 1]] - flattened[edges[:, 0]]
    material_delta = material[edges[:, 1]] - material[edges[:, 0]]
    dimensions = torch.stack((height.new_tensor(1.0), height))
    expected = torch.linalg.vector_norm(material_delta * dimensions, dim=-1)
    return torch.linalg.vector_norm(delta, dim=-1) / expected - 1


def _uniform_polyline(points, count):
    points = np.asarray(points)
    distance = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=-1).cumsum()]
    selected = np.linspace(0, distance[-1], count)
    return np.stack(
        [np.interp(selected, distance, points[:, axis]) for axis in range(2)],
        axis=-1,
    )


def _initial_camera(evidence, image_hw, mesh_hw, focal_scale, sign):
    corners = np.asarray(evidence.corners, dtype=np.float64)
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=-1)
    height = float(
        np.clip((lengths[1] + lengths[3]) / (lengths[0] + lengths[2]), 0.1, 10)
    )
    focal = max(image_hw) * focal_scale
    center = (np.asarray(image_hw[::-1]) - 1) / 2
    intrinsic = np.array(
        [[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]],
        dtype=np.float64,
    )
    world_corners = np.array(
        [
            [-0.5, -height / 2, 0],
            [0.5, -height / 2, 0],
            [0.5, height / 2, 0],
            [-0.5, height / 2, 0],
        ],
        dtype=np.float64,
    )
    success, rotation, translation = cv2.solvePnP(
        world_corners, corners, intrinsic, None, flags=cv2.SOLVEPNP_IPPE
    )

    if not success:
        raise ValueError("The image corners did not initialize a finite camera")

    material = material_lattice(mesh_hw)
    world = np.dstack(
        ((material[..., 0] - 0.5), (material[..., 1] - 0.5) * height, np.zeros(mesh_hw))
    )
    vertices = world @ cv2.Rodrigues(rotation)[0].T + translation.ravel()
    depth = vertices[..., 2:]

    if depth.min() <= 1e-4:
        raise ValueError("The inferred camera initialization has nonpositive depth")

    u, v = material[..., 0], material[..., 1]
    perturbation = np.sin(np.pi * u) * np.sin(2 * np.pi * v)
    perturbation += 0.5 * np.sin(2 * np.pi * u) * np.sin(np.pi * v)
    depth = depth * (1 + sign * 0.003 * perturbation[..., None])
    rectangle = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(rectangle, corners.astype(np.float32))
    projected = cv2.perspectiveTransform(material.astype(np.float32), homography)
    vertices = np.concatenate(((projected - center) / focal * depth, depth), axis=-1)
    return SheetMeshCamera(vertices, focal, height, tuple(image_hw))


def _initial_trace_levels(evidence):
    rectangle = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(
        evidence.corners.astype(np.float32), rectangle
    )
    levels = []

    for trace in evidence.traces:
        uv = cv2.perspectiveTransform(trace.xy[None].astype(np.float32), transform)[0]
        across_axis = 1 if trace.kind == "paper-u" else 0
        levels.append(np.clip(np.median(uv[:, across_axis]), 0.005, 0.995))

    return np.asarray(levels)


def _prepare_scene(camera, evidence, trace_levels, device):
    def floating(value):
        return torch.as_tensor(value, dtype=torch.float64, device=device)

    mesh_hw = camera.vertices.shape[:2]
    scale = max(camera.image_hw)
    material = material_lattice(mesh_hw).reshape(-1, 2)
    faces, edges, hinges = mesh_structure(mesh_hw)
    center = floating((np.asarray(camera.image_hw[::-1]) - 1) / 2)
    xy = floating(camera.grid(mesh_hw))
    depth = floating(camera.vertices[..., 2:])
    initial_depth = depth.log()
    initial_focal = math.log(camera.focal / scale)
    levels = floating(trace_levels)
    logit_levels = torch.logit(levels) if len(levels) else levels
    parameters = {
        "xy": (xy / scale).detach().clone().requires_grad_(),
        "log_depth": initial_depth.detach().clone().requires_grad_(),
        "log_focal": floating(initial_focal).requires_grad_(),
        "log_height": floating(math.log(camera.height)).requires_grad_(),
        "trace_levels": logit_levels.detach().clone().requires_grad_(),
    }
    groups = []

    for axis, kind in enumerate(("paper-u", "paper-v")):
        indices = [
            index for index, trace in enumerate(evidence.traces) if trace.kind == kind
        ]

        if not indices:
            continue

        observations = [evidence.traces[index].xy for index in indices]
        maximum_points = max(len(points) for points in observations)
        points = np.zeros((len(indices), maximum_points, 2))
        valid = np.zeros((len(indices), maximum_points))

        for row, observed in enumerate(observations):
            points[row, : len(observed)] = observed
            valid[row, : len(observed)] = 1

        groups.append(
            {
                "axis": axis,
                "indices": torch.tensor(indices, device=device),
                "points": floating(points),
                "valid": floating(valid),
                "scores": floating([evidence.traces[index].score for index in indices]),
            }
        )

    triangles = xy.reshape(-1, 2)[torch.as_tensor(faces, device=device)]
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scene = {
        "image_hw": camera.image_hw,
        "scale": scale,
        "center": center,
        "material": floating(material),
        "faces": torch.tensor(faces, device=device),
        "edges": torch.tensor(edges, device=device),
        "hinges": torch.tensor(hinges, device=device),
        "corners": floating(evidence.corners),
        "sides": [floating(_uniform_polyline(side, 96)) for side in evidence.sides],
        "groups": groups,
        "initial_log_depth": initial_depth,
        "initial_log_focal": floating(initial_focal),
        "initial_projected_area": area.median().clamp_min(1e-6),
    }
    return parameters, scene


def _decode(parameters, scene):
    xy = parameters["xy"] * scene["scale"]
    depth = parameters["log_depth"].clamp(-5, 5).exp()
    focal = parameters["log_focal"].clamp(math.log(0.3), math.log(8)).exp()
    focal = focal * scene["scale"]
    height = parameters["log_height"].clamp(math.log(0.05), math.log(20)).exp()
    vertices = torch.cat(((xy - scene["center"]) / focal * depth, depth), dim=-1)
    return xy, vertices, focal, height


def _curve_loss(points, curves, valid=None):
    distance = (point_curve_squared(points, curves) + 1e-12).sqrt()
    loss = F.smooth_l1_loss(
        distance, torch.zeros_like(distance), beta=2.5, reduction="none"
    )

    if valid is None:
        return loss.mean(-1)

    return (loss * valid).sum(-1) / valid.sum(-1).clamp_min(1)


def _objective(parameters, scene, metric_weight):
    xy, vertices, focal, height = _decode(parameters, scene)
    sides = (xy[0], xy[:, -1], xy[-1].flip(0), xy[:, 0].flip(0))
    boundary = xy.new_tensor(0.0)

    for observed, curve in zip(scene["sides"], sides):
        forward = _curve_loss(observed[None], curve[None]).mean()
        reverse = _curve_loss(curve[None], observed[None]).mean()
        boundary = boundary + (forward + reverse) / 8

    corners = torch.stack((xy[0, 0], xy[0, -1], xy[-1, -1], xy[-1, 0]))
    corner_loss = F.smooth_l1_loss(corners, scene["corners"], beta=2.5)
    levels = parameters["trace_levels"].sigmoid()
    trace_loss = xy.new_tensor(0.0)
    total_score = xy.new_tensor(0.0)

    for group in scene["groups"]:
        surface = material_trace_vertices(
            vertices, levels[group["indices"]], group["axis"]
        )
        curves = project_vertices(surface, focal, scene["center"])
        residual = _curve_loss(group["points"], curves, group["valid"])
        trace_loss = trace_loss + (residual * group["scores"]).sum()
        total_score = total_score + group["scores"].sum()

    trace_loss = trace_loss / total_score.clamp_min(1e-6)
    strain = relative_metric_strain(vertices, scene["material"], scene["edges"], height)
    triangles = vertices.reshape(-1, 3)[scene["faces"]]
    normals = torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = F.normalize(normals, dim=-1, eps=1e-12)
    hinges = scene["hinges"]
    bending = (normals[hinges[:, 1]] - normals[hinges[:, 0]]).square().sum(-1).mean()
    image_triangles = xy.reshape(-1, 2)[scene["faces"]]
    first = image_triangles[:, 1] - image_triangles[:, 0]
    second = image_triangles[:, 2] - image_triangles[:, 0]
    area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    relative_area = area / scene["initial_projected_area"]
    foldover = (0.03 - relative_area).clamp_min(0).square().mean()
    extent = xy.new_tensor([scene["image_hw"][1] - 1, scene["image_hw"][0] - 1])
    exterior = (-xy).clamp_min(0) + (xy - extent).clamp_min(0)
    focal_prior = (parameters["log_focal"] - scene["initial_log_focal"]).square()
    depth_prior = (parameters["log_depth"] - scene["initial_log_depth"]).square().mean()
    terms = {
        "boundary": boundary,
        "corners": corner_loss,
        "traces": trace_loss,
        "metric": strain.square().mean(),
        "bending": bending,
        "foldover": foldover,
        "outside_photo": exterior.square().mean(),
        "focal_prior": focal_prior,
        "depth_prior": depth_prior,
    }
    total = (
        2 * boundary
        + 4 * corner_loss
        + trace_loss
        + metric_weight * terms["metric"]
        + 0.05 * bending
        + 10000 * foldover
        + 0.1 * terms["outside_photo"]
        + 0.005 * focal_prior
        + 0.001 * depth_prior
    )
    return total, terms


def _run_stage(parameters, scene, metric_weight, maximum_iterations):
    optimizer = torch.optim.LBFGS(
        list(parameters.values()),
        lr=0.5,
        max_iter=maximum_iterations,
        tolerance_grad=1e-7,
        tolerance_change=1e-10,
        history_size=15,
        line_search_fn="strong_wolfe",
    )
    evaluations = 0

    def closure():
        nonlocal evaluations
        optimizer.zero_grad()
        loss, _ = _objective(parameters, scene, metric_weight)

        if not torch.isfinite(loss):
            raise ValueError("Nonfinite classical sheet fitting objective")

        loss.backward()
        evaluations += 1

        if any(
            value.grad is not None and not torch.isfinite(value.grad).all()
            for value in parameters.values()
        ):
            raise ValueError("Nonfinite classical sheet fitting gradient")

        return loss

    optimizer.step(closure)

    with torch.no_grad():
        loss, terms = _objective(parameters, scene, metric_weight)

    return {
        "metric_weight": metric_weight,
        "objective": float(loss),
        "function_evaluations": evaluations,
        "terms": {key: float(value) for key, value in terms.items()},
    }


def _camera_from_parameters(parameters, scene):
    with torch.no_grad():
        _, vertices, focal, height = _decode(parameters, scene)

    return SheetMeshCamera(
        vertices.cpu().numpy(), float(focal), float(height), scene["image_hw"]
    )


@dataclass(frozen=True)
class SheetMeshFit:
    camera: SheetMeshCamera
    trace_levels: np.ndarray
    diagnostics: dict


def fit_isometric_sheet(
    evidence,
    image_hw,
    *,
    resolutions=((9, 7), (17, 13), (33, 25)),
    focal_scales=(0.7, 1.4, 2.8),
    maximum_iterations=40,
    device="cpu",
):
    if (
        type(maximum_iterations) is not int
        or maximum_iterations < 1
        or not resolutions
        or not focal_scales
        or any(
            not math.isfinite(scale) or not 0.3 <= scale <= 8 for scale in focal_scales
        )
        or any(trace.kind not in {"paper-u", "paper-v"} for trace in evidence.traces)
    ):
        raise ValueError("Invalid non-ML sheet fitting options or trace axes")

    for resolution in resolutions:
        material_lattice(resolution)

    start = time.perf_counter()
    initial_levels = _initial_trace_levels(evidence)
    candidates = []
    attempts = []

    for seed_index, focal_scale in enumerate(focal_scales):
        stages = []

        try:
            camera = _initial_camera(
                evidence,
                image_hw,
                resolutions[0],
                focal_scale,
                sign=1 if seed_index % 2 else -1,
            )
            levels = initial_levels.copy()

            for resolution in resolutions:
                vertices = camera.surface(material_lattice(resolution))
                camera = SheetMeshCamera(
                    vertices, camera.focal, camera.height, tuple(image_hw)
                )
                parameters, scene = _prepare_scene(camera, evidence, levels, device)

                for weight in (100.0, 3000.0, 100000.0):
                    stage = _run_stage(parameters, scene, weight, maximum_iterations)
                    stage["mesh_hw"] = list(resolution)
                    stages.append(stage)

                camera = _camera_from_parameters(parameters, scene)
                levels = parameters["trace_levels"].detach().sigmoid().cpu().numpy()

            topology = camera.topology()
            strain = np.abs(camera.metric_errors())

            if np.percentile(strain, 95) > 0.05:
                raise ValueError(
                    "The fitted sheet exceeded five-percent p95 material strain"
                )

            candidate = {
                "focal_scale_initialization": focal_scale,
                "objective": stages[-1]["objective"],
                "stages": stages,
                "topology": topology,
                "relative_length_error": {
                    "median": float(np.median(strain)),
                    "p95": float(np.percentile(strain, 95)),
                    "maximum": float(strain.max()),
                },
                "status": "ok",
            }
            candidates.append((camera, levels, candidate))
            attempts.append(candidate)
        except (ValueError, cv2.error) as error:
            attempts.append(
                {
                    "focal_scale_initialization": focal_scale,
                    "status": "rejected",
                    "reason": str(error),
                    "stages": stages,
                }
            )

    if not candidates:
        reasons = "; ".join(attempt["reason"] for attempt in attempts)
        raise ValueError("No valid classical isometric-sheet fit: " + reasons)

    camera, levels, selected = min(
        candidates, key=lambda candidate: candidate[2]["objective"]
    )
    return SheetMeshFit(
        camera,
        levels,
        {
            "model": "two-dimensional triangulated camera-space sheet",
            "uses_learned_weights": False,
            "uses_supplied_camera_intrinsics": False,
            "camera_principal_point": "image center; square pixels; zero distortion",
            "inferred_focal_px": camera.focal,
            "inferred_height_to_unit_width": camera.height,
            "image_hw": list(image_hw),
            "resolutions": [list(resolution) for resolution in resolutions],
            "maximum_iterations_per_weight": maximum_iterations,
            "metric_weights": [100, 3000, 100000],
            "selection": "lowest final image-and-physical objective among topology-valid seeds",
            "selected": selected,
            "attempts": attempts,
            "fit_wall_seconds": time.perf_counter() - start,
        },
    )
