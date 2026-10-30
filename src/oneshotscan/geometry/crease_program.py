"""Metric-preserving kinematics for noncrossing crease programs.

A program partitions a unit rectangle using chords with endpoints on the page
boundary. Its face-adjacency graph is a tree. Hinge rotations preserve each
panel's lengths and keep adjoining edges connected. Crossing-crease mechanisms,
self-collision, camera inference and RGB program inference are separate tasks.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


EPSILON = 1e-10


@dataclass(frozen=True)
class CreaseLayout:
    vertices_uv: np.ndarray
    faces: tuple[np.ndarray, ...]
    creases_uv: np.ndarray
    tree: np.ndarray
    root_face: int


@dataclass(frozen=True)
class PosedProgram:
    layout: CreaseLayout
    transforms: torch.Tensor
    aspect_ratio: torch.Tensor


@dataclass(frozen=True)
class ProgramPoints:
    xyz: torch.Tensor
    face_index: torch.Tensor
    valid: torch.Tensor


def _cross(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _area(polygon):
    return float(_cross(polygon, np.roll(polygon, -1, axis=0)).sum() / 2)


def _clean_polygon(points):
    kept = []

    for point in points:
        if not kept or np.linalg.norm(point - kept[-1]) > EPSILON:
            kept.append(point)

    if len(kept) > 1 and np.linalg.norm(kept[0] - kept[-1]) <= EPSILON:
        kept.pop()

    return np.asarray(kept, dtype=float).reshape(-1, 2)


def _clip(polygon, first, second, side):
    distances = side * _cross(second - first, polygon - first)
    distances[np.abs(distances) < EPSILON] = 0
    result = []

    for index, current in enumerate(polygon):
        previous = polygon[index - 1]
        before, after = distances[index - 1], distances[index]

        if (before >= 0) != (after >= 0):
            fraction = before / (before - after)
            result.append(previous + fraction * (current - previous))

        if after >= 0:
            result.append(current)

    return _clean_polygon(result)


def _checked_creases(creases):
    creases = np.asarray(creases, dtype=float)

    if creases.shape == (0,):
        creases = np.empty((0, 2, 2), dtype=float)

    if creases.ndim != 3 or creases.shape[1:] != (2, 2):
        raise ValueError("Creases must have shape K by 2 by 2")

    if len(creases) > 256 or not np.isfinite(creases).all():
        raise ValueError("Crease programs require at most 256 finite chords")

    if (creases < -EPSILON).any() or (creases > 1 + EPSILON).any():
        raise ValueError("Crease endpoints must lie in the unit rectangle")

    creases = np.where(np.abs(creases) < EPSILON, 0.0, creases)
    creases = np.where(np.abs(creases - 1) < EPSILON, 1.0, creases)
    on_boundary = ((creases == 0) | (creases == 1)).any(axis=-1)

    if not on_boundary.all():
        raise ValueError("Every chord endpoint must lie on the page boundary")

    midpoint = creases.mean(axis=1)

    if ((midpoint <= EPSILON) | (midpoint >= 1 - EPSILON)).any():
        raise ValueError("Every chord must cross the interior of the page")

    for index, (first, second) in enumerate(creases):
        direction = second - first

        for other_first, other_second in creases[:index]:
            other_direction = other_second - other_first
            denominator = _cross(direction, other_direction)

            if abs(denominator) < EPSILON:
                if abs(_cross(other_first - first, direction)) < EPSILON:
                    raise ValueError("Collinear or duplicate crease chords are invalid")

                continue

            offset = other_first - first
            along = _cross(offset, other_direction) / denominator
            other_along = _cross(offset, direction) / denominator
            intersects = (
                -EPSILON <= along <= 1 + EPSILON
                and -EPSILON <= other_along <= 1 + EPSILON
            )
            shared_endpoint = (
                min(abs(along), abs(along - 1)) <= EPSILON
                and min(abs(other_along), abs(other_along - 1)) <= EPSILON
            )

            if intersects and not shared_endpoint:
                raise ValueError("This program language excludes crossing creases")

    return creases.copy()


def build_crease_layout(creases):
    """Build a complete rectangular panel partition and its rooted hinge tree."""
    creases = _checked_creases(creases)
    rectangle = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    polygons = [rectangle]

    for first, second in creases:
        updated = []
        split_count = 0

        for polygon in polygons:
            distance = _cross(second - first, polygon - first)

            if distance.min() < -EPSILON and distance.max() > EPSILON:
                children = (
                    _clip(polygon, first, second, 1),
                    _clip(polygon, first, second, -1),
                )

                if any(len(child) < 3 or _area(child) <= EPSILON for child in children):
                    raise ValueError("Crease subdivision creates a degenerate panel")

                updated.extend(children)
                split_count += 1
            else:
                updated.append(polygon)

        if split_count != 1:
            raise ValueError("Every new crease must split exactly one current panel")

        polygons = updated

    vertices = list(rectangle)

    for point in creases.reshape(-1, 2):
        if min(np.linalg.norm(point - known) for known in vertices) > EPSILON:
            vertices.append(point.copy())

    vertices = np.asarray(vertices)
    faces = []

    for polygon in polygons:
        distance = np.linalg.norm(polygon[:, None] - vertices[None], axis=-1)
        indices = distance.argmin(axis=1)

        if distance[np.arange(len(polygon)), indices].max() > 64 * EPSILON:
            raise ValueError("Subdivision introduced an unregistered intersection")

        faces.append(indices.astype(np.int64))

    edge_faces = {}

    for face_index, face in enumerate(faces):
        for first, second in zip(face, np.roll(face, -1), strict=True):
            edge = tuple(sorted((int(first), int(second))))
            edge_faces.setdefault(edge, []).append(face_index)

    adjacency = [[] for _ in faces]
    hinge_edges = set()

    for index, endpoints in enumerate(creases):
        indices = np.linalg.norm(endpoints[:, None] - vertices[None], axis=-1).argmin(
            axis=1
        )
        edge = tuple(sorted(map(int, indices)))
        adjacent = edge_faces.get(edge, [])

        if len(adjacent) != 2:
            raise ValueError("Every crease must join exactly two panels")

        first, second = adjacent
        adjacency[first].append((second, index))
        adjacency[second].append((first, index))
        hinge_edges.add(edge)

    for edge, adjacent in edge_faces.items():
        if edge in hinge_edges:
            continue

        positions = vertices[list(edge)]
        boundary = ((positions == 0).all(axis=0) | (positions == 1).all(axis=0)).any()

        if len(adjacent) != 1 or not boundary:
            raise ValueError("Panel partition has an unshared internal edge")

    root = int(np.argmax([_area(vertices[face]) for face in faces]))
    queue = deque([root])
    visited = {root}
    tree = []

    while queue:
        parent = queue.popleft()

        for child, crease_index in adjacency[parent]:
            if child in visited:
                continue

            visited.add(child)
            queue.append(child)
            tree.append((parent, child, crease_index))

    if len(visited) != len(faces) or len(tree) != len(creases):
        raise ValueError("Panel adjacency must form one connected tree")

    if not np.isclose(
        sum(_area(vertices[face]) for face in faces), 1, atol=EPSILON, rtol=0
    ):
        raise ValueError("Panel partition does not cover the complete unit page")

    tree = np.asarray(tree, dtype=np.int64).reshape(-1, 3)

    for array in (vertices, creases, tree, *faces):
        array.setflags(write=False)

    return CreaseLayout(vertices, tuple(faces), creases, tree, root)


def _hinge_transform(endpoints, angle, aspect):
    scale = torch.stack((aspect, torch.ones_like(aspect)))
    xy = endpoints * scale
    zero = torch.zeros_like(aspect)
    origin = torch.cat((xy[0], zero[None]))
    axis = torch.cat((xy[1] - xy[0], zero[None]))
    axis = axis / torch.linalg.vector_norm(axis)
    x, y, z = axis.unbind()
    skew = torch.stack(
        (
            torch.stack((zero, -z, y)),
            torch.stack((z, zero, -x)),
            torch.stack((-y, x, zero)),
        )
    )
    identity = torch.eye(3, dtype=angle.dtype, device=angle.device)
    rotation = (
        identity + torch.sin(angle) * skew + (1 - torch.cos(angle)) * (skew @ skew)
    )
    translation = origin - rotation @ origin
    upper = torch.cat((rotation, translation[:, None]), dim=1)
    bottom = torch.tensor([[0, 0, 0, 1]], dtype=angle.dtype, device=angle.device)
    return torch.cat((upper, bottom), dim=0)


def pose_program(layout, angles, aspect_ratio):
    """Evaluate exact hinge kinematics; aspect is inferred by a future scanner."""
    if not isinstance(angles, torch.Tensor) or not angles.is_floating_point():
        raise TypeError("Angles must be a floating-point tensor")

    if angles.shape != (len(layout.creases_uv),) or not bool(
        torch.isfinite(angles).all()
    ):
        raise ValueError("Angles must contain one finite value per crease")

    aspect = torch.as_tensor(aspect_ratio, dtype=angles.dtype, device=angles.device)

    if aspect.ndim != 0 or not bool(torch.isfinite(aspect)) or not bool(aspect > 0):
        raise ValueError("Page aspect ratio must be a finite positive scalar")

    transforms = [None] * len(layout.faces)
    transforms[layout.root_face] = torch.eye(
        4, dtype=angles.dtype, device=angles.device
    )

    for parent, child, crease_index in layout.tree:
        endpoints = torch.tensor(
            layout.creases_uv[crease_index], dtype=angles.dtype, device=angles.device
        )
        hinge = _hinge_transform(endpoints, angles[crease_index], aspect)
        transforms[child] = transforms[parent] @ hinge

    return PosedProgram(layout, torch.stack(transforms), aspect)


def sample_program(program, uv):
    """Evaluate material points with explicit support; exterior points remain invalid."""
    if not isinstance(uv, torch.Tensor) or not uv.is_floating_point():
        raise TypeError("Material points must be a floating-point tensor")

    if uv.ndim < 1 or uv.shape[-1] != 2 or not bool(torch.isfinite(uv).all()):
        raise ValueError("Material points must be finite floating-point pairs")

    layout, transforms, aspect = (
        program.layout,
        program.transforms,
        program.aspect_ratio,
    )

    if transforms.shape != (len(layout.faces), 4, 4):
        raise ValueError("Transforms must contain one homogeneous matrix per panel")

    if not bool(torch.isfinite(transforms).all()):
        raise ValueError("Panel transforms must be finite")

    if transforms.device != uv.device or transforms.dtype != uv.dtype:
        raise ValueError("Transforms and material points must share device and dtype")

    if aspect.ndim != 0 or not bool(torch.isfinite(aspect)) or not bool(aspect > 0):
        raise ValueError("Page aspect ratio must be a finite positive scalar")

    points = uv.reshape(-1, 2)
    assigned = torch.full((len(points),), -1, dtype=torch.int64, device=uv.device)
    tolerance = 64 * torch.finfo(uv.dtype).eps

    for index, face in enumerate(layout.faces):
        polygon = torch.tensor(
            layout.vertices_uv[face], dtype=uv.dtype, device=uv.device
        )
        edge = torch.roll(polygon, -1, dims=0) - polygon
        offset = points[:, None] - polygon[None]
        cross = edge[None, :, 0] * offset[..., 1] - edge[None, :, 1] * offset[..., 0]
        inside = (cross >= -tolerance).all(dim=1)
        assigned = torch.where((assigned < 0) & inside, index, assigned)

    scale = torch.stack((aspect, torch.ones_like(aspect)))
    xy = points * scale
    local = torch.cat(
        (xy, torch.zeros_like(xy[:, :1]), torch.ones_like(xy[:, :1])), dim=1
    )
    selected = transforms[assigned.clamp_min(0)]
    xyz = (selected @ local[..., None])[..., :3, 0]
    valid = assigned >= 0
    xyz = torch.where(valid[:, None], xyz, torch.zeros_like(xyz))
    shape = uv.shape[:-1]
    return ProgramPoints(
        xyz.reshape(*shape, 3), assigned.reshape(shape), valid.reshape(shape)
    )
