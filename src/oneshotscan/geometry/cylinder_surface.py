"""Uncalibrated, arc-length generalized-cylinder geometry."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


KNOTS = 9
CORNER_UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)


@dataclass(frozen=True)
class CylinderEvidence:
    corners: np.ndarray
    sides: tuple
    chains: tuple
    image_hw: tuple


def cross_section(material_u, angles):
    """Integrate a piecewise-linear tangent angle exactly, with unit arc length."""
    angles = np.asarray(angles, dtype=float)
    material_u = np.asarray(material_u, dtype=float)

    if angles.shape != (KNOTS,) or not np.isfinite(angles).all():
        raise ValueError("Nine finite tangent-angle knots are required")

    spacing = 1 / (KNOTS - 1)
    turn = np.diff(angles)
    middle = (angles[:-1] + angles[1:]) / 2
    chord = spacing * np.sinc(turn / (2 * np.pi))
    increments = chord[:, None] * np.stack((np.cos(middle), np.sin(middle)), axis=-1)
    nodes = np.concatenate((np.zeros((1, 2)), np.cumsum(increments, axis=0)))
    indices = np.clip(np.floor(material_u / spacing).astype(int), 0, KNOTS - 2)
    fraction = (material_u - indices * spacing) / spacing
    local_turn = fraction * turn[indices]
    local_middle = angles[indices] + local_turn / 2
    local_chord = spacing * fraction * np.sinc(local_turn / (2 * np.pi))
    displacement = local_chord[..., None] * np.stack(
        (np.cos(local_middle), np.sin(local_middle)), axis=-1
    )
    position = nodes[indices] + displacement
    position -= (nodes[0] + nodes[-1]) / 2
    local_angle = angles[indices] + local_turn
    tangent = np.stack((np.cos(local_angle), np.sin(local_angle)), axis=-1)
    return position, tangent


def decode_parameters(parameters):
    parameters = np.asarray(parameters, dtype=float)

    if parameters.shape != (16,) or not np.isfinite(parameters).all():
        raise ValueError("The cylindrical model requires sixteen finite parameters")

    rotation = cv2.Rodrigues(parameters[:3])[0]
    translation = np.array([parameters[3], parameters[4], np.exp(parameters[5])])
    focal, height = np.exp(parameters[6:8])
    angles = np.insert(parameters[8:], KNOTS // 2, 0.0)
    return rotation, translation, focal, height, angles


def project_surface(parameters, material_uv):
    rotation, translation, focal, height, angles = decode_parameters(parameters)
    material_uv = np.asarray(material_uv, dtype=float)
    section, _ = cross_section(material_uv[..., 0], angles)
    surface = np.stack(
        (section[..., 0], height * (material_uv[..., 1] - 0.5), section[..., 1]),
        axis=-1,
    )
    camera = surface @ rotation.T + translation
    depth = camera[..., 2]
    denominator = np.maximum(depth, 1e-6)
    return focal * camera[..., :2] / denominator[..., None], depth


def invert_surface(parameters, image_xy, *, iterations=16):
    """Intersect camera rays with the cross-section in its perpendicular plane."""
    rotation, translation, focal, height, angles = decode_parameters(parameters)
    image_xy = np.asarray(image_xy, dtype=float)
    rays = np.concatenate(
        (image_xy / focal, np.ones((*image_xy.shape[:-1], 1))), axis=-1
    )
    directions = rays @ rotation
    origin = -translation @ rotation
    material_u = np.full(image_xy.shape[:-1], 0.5)

    for _ in range(iterations):
        section, tangent = cross_section(material_u, angles)
        section_delta = section - origin[[0, 2]]
        residual = (
            section_delta[..., 0] * directions[..., 2]
            - section_delta[..., 1] * directions[..., 0]
        )
        derivative = (
            tangent[..., 0] * directions[..., 2] - tangent[..., 1] * directions[..., 0]
        )
        safe_derivative = np.where(
            np.abs(derivative) > 1e-7,
            derivative,
            np.where(derivative >= 0, 1e-7, -1e-7),
        )
        step = np.clip(residual / safe_derivative, -0.25, 0.25)
        material_u = np.clip(material_u - step, -0.5, 1.5)

    section, _ = cross_section(material_u, angles)
    difference = section - origin[[0, 2]]
    plane_directions = directions[..., [0, 2]]
    ray_distance = (difference * plane_directions).sum(axis=-1) / np.maximum(
        (plane_directions * plane_directions).sum(axis=-1), 1e-10
    )
    material_v = (origin[1] + ray_distance * directions[..., 1]) / height + 0.5
    material_uv = np.stack((material_u, material_v), axis=-1)
    replay, depth = project_surface(parameters, material_uv)
    error = np.linalg.norm(replay - image_xy, axis=-1)
    return material_uv, error, depth


def normalized_photo(points, image_hw):
    center = (np.asarray(image_hw[::-1]) - 1) / 2
    return (np.asarray(points) - center) / max(image_hw)


def source_photo(points, image_hw):
    center = (np.asarray(image_hw[::-1]) - 1) / 2
    return np.asarray(points) * max(image_hw) + center


def initial_parameters(corners, image_hw, focal):
    normalized = normalized_photo(corners, image_hw).astype(np.float32)
    homography = cv2.getPerspectiveTransform(
        (CORNER_UV - 0.5).astype(np.float32), normalized
    )
    inverse_camera = np.diag([1 / focal, 1 / focal, 1.0])
    calibrated = inverse_camera @ homography
    horizontal = np.linalg.norm(calibrated[:, 0])
    vertical = np.linalg.norm(calibrated[:, 1])

    if min(horizontal, vertical) <= 1e-8:
        raise ValueError("The contrast quadrilateral is degenerate")

    first = calibrated[:, 0] / horizontal
    second = calibrated[:, 1] / vertical
    third = np.cross(first, second)
    left, _, right = np.linalg.svd(np.stack((first, second, third), axis=1))
    rotation = left @ right

    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right

    translation = calibrated[:, 2] / horizontal

    if translation[2] <= 0:
        raise ValueError("The initial page lies behind the inferred camera")

    parameters = np.zeros(16)
    parameters[:3] = cv2.Rodrigues(rotation)[0].ravel()
    parameters[3:5] = translation[:2]
    parameters[5] = np.log(translation[2])
    parameters[6] = np.log(focal)
    parameters[7] = np.log(vertical / horizontal)
    return parameters


def parameter_bounds():
    lower = np.array(
        [-3.2] * 3 + [-30, -30, np.log(0.15), np.log(0.35), np.log(0.08)] + [-1.3] * 8
    )
    upper = np.array(
        [3.2] * 3 + [30, 30, np.log(60), np.log(8), np.log(12)] + [1.3] * 8
    )
    return lower, upper


def cylinder_residual(parameters, evidence, *, turn=0, use_content=True):
    _, translation, focal, height, angles = decode_parameters(parameters)
    magnification = np.clip(focal / translation[2], 0.02, 5)
    predicted_corners, corner_depth = project_surface(parameters, CORNER_UV)
    corner_error = 3 * (
        predicted_corners - normalized_photo(evidence.corners, evidence.image_hw)
    )
    residuals = [corner_error.ravel()]
    groups = list(evidence.sides)

    if use_content:
        groups.extend(chain["xy"] for chain in evidence.chains)

    lengths = [len(group) for group in groups]
    boundaries = np.concatenate(([0], np.cumsum(lengths)))
    all_points = normalized_photo(np.concatenate(groups), evidence.image_hw)
    all_material, all_inverse_error, all_depth = invert_surface(parameters, all_points)

    for side_index, side in enumerate(evidence.sides):
        selected = slice(boundaries[side_index], boundaries[side_index + 1])
        material = all_material[selected]
        inverse_error = all_inverse_error[selected]
        depth = all_depth[selected]
        axis = 1 if side_index % 2 == 0 else 0
        target = 1.0 if side_index in (1, 2) else 0.0
        axis_scale = height if axis == 1 else 1.0
        residuals.append((material[:, axis] - target) * magnification * axis_scale)
        residuals.append(inverse_error)
        residuals.append(np.minimum(depth - 0.05, 0))

    if use_content:
        for chain_index, chain in enumerate(evidence.chains, start=4):
            selected = slice(boundaries[chain_index], boundaries[chain_index + 1])
            material = all_material[selected]
            inverse_error = all_inverse_error[selected]
            depth = all_depth[selected]
            constant_axis = (chain["axis"] + turn) % 2
            coordinates = material[:, constant_axis]
            centered = coordinates - np.median(coordinates)
            axis_scale = height if constant_axis == 1 else 1.0
            weight = 0.35 * np.sqrt(chain["score"])
            residuals.append(weight * magnification * axis_scale * centered)
            residuals.append(inverse_error * weight)
            residuals.append(np.minimum(depth - 0.05, 0) * weight)

    residuals.append(np.minimum(corner_depth - 0.05, 0))
    residuals.append(np.diff(angles, n=2) * 0.001)
    residuals.append(angles * 0.0002)
    residuals.append(np.array([(parameters[6] - np.log(1.2)) * 0.001]))
    return np.concatenate(residuals)


def fit_cylinder(evidence, *, use_content=True, maximum_evaluations=120):
    bounds = parameter_bounds()
    candidates = []
    failures = []

    for turn in (0, 1):
        rotated = CylinderEvidence(
            corners=np.roll(evidence.corners, -turn, axis=0),
            sides=evidence.sides[turn:] + evidence.sides[:turn],
            chains=evidence.chains,
            image_hw=evidence.image_hw,
        )

        for focal in (0.7, 1.4, 2.8):
            try:
                initial = initial_parameters(rotated.corners, evidence.image_hw, focal)
                initial = np.clip(initial, bounds[0] + 1e-6, bounds[1] - 1e-6)
                result = least_squares(
                    cylinder_residual,
                    initial,
                    bounds=bounds,
                    args=(rotated,),
                    kwargs={"turn": turn, "use_content": use_content},
                    loss="soft_l1",
                    f_scale=0.002,
                    max_nfev=maximum_evaluations,
                    diff_step=1e-4,
                    ftol=1e-6,
                    xtol=1e-6,
                    gtol=1e-6,
                )
                residual = cylinder_residual(
                    result.x, rotated, turn=turn, use_content=use_content
                )
                score = float(
                    np.mean(2 * 0.002**2 * (np.sqrt(1 + (residual / 0.002) ** 2) - 1))
                )
                candidates.append(
                    {
                        "parameters": result.x,
                        "turn": turn,
                        "initial_focal": focal,
                        "objective": score,
                        "evaluations": result.nfev,
                        "converged": bool(result.success),
                    }
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                failures.append(str(error))

    if not candidates:
        raise ValueError("Every inferred-camera cylinder candidate failed")

    selected = min(candidates, key=lambda candidate: candidate["objective"])
    selected["candidates"] = [
        {name: value for name, value in candidate.items() if name != "parameters"}
        for candidate in candidates
    ]
    selected["failed_candidates"] = failures
    return selected
