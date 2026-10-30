from dataclasses import replace

import numpy as np
import pytest


torch = pytest.importorskip("torch")

from oneshotscan.geometry.crease_program import (
    build_crease_layout,
    pose_program,
    sample_program,
)


PARALLEL = np.array([[[0.3, 0], [0.3, 1]], [[0.7, 0], [0.7, 1]]])
FAN = np.array([[[0, 0], [1, 0.3]], [[0, 0], [1, 0.6]], [[0, 0], [1, 1]]])
MIXED = np.array([[[0, 0.6], [0.25, 1]], [[0.5, 0], [0.5, 1]]])


def material_lattice():
    x, y = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 1, 177))
    return torch.tensor(np.stack((x, y), axis=-1), dtype=torch.float64)


def face_vertices(program, index):
    uv = torch.tensor(
        program.layout.vertices_uv[program.layout.faces[index]],
        dtype=program.transforms.dtype,
        device=program.transforms.device,
    )
    xy = uv * torch.stack((program.aspect_ratio, torch.ones_like(program.aspect_ratio)))
    local = torch.cat(
        (xy, torch.zeros_like(xy[:, :1]), torch.ones_like(xy[:, :1])), dim=1
    )
    return (program.transforms[index] @ local.T).T[:, :3]


@pytest.mark.parametrize("creases", [[], PARALLEL, FAN, MIXED])
def test_layout_is_complete_connected_and_has_one_panel_per_tree_vertex(creases):
    layout = build_crease_layout(creases)
    assert len(layout.faces) == len(layout.creases_uv) + 1
    assert len(layout.tree) == len(layout.creases_uv)
    assert not layout.vertices_uv.flags.writeable
    assert not layout.tree.flags.writeable
    pose = pose_program(
        layout, torch.zeros(len(layout.creases_uv), dtype=torch.float64), 1.7
    )
    uv = material_lattice()
    sampled = sample_program(pose, uv)
    assert bool(sampled.valid.all())
    assert sampled.xyz.shape == (177, 121, 3)
    torch.testing.assert_close(sampled.xyz[..., 0], uv[..., 0] * 1.7)
    torch.testing.assert_close(sampled.xyz[..., 1], uv[..., 1])
    torch.testing.assert_close(sampled.xyz[..., 2], torch.zeros_like(uv[..., 0]))


@pytest.mark.parametrize("creases", [PARALLEL, FAN, MIXED])
def test_hinge_rotations_preserve_every_panel_distance(creases):
    layout = build_crease_layout(creases)
    angles = torch.linspace(-1.1, 0.9, len(creases), dtype=torch.float64)
    program = pose_program(layout, angles, 1.4)

    for index, face in enumerate(layout.faces):
        reference = torch.tensor(layout.vertices_uv[face], dtype=torch.float64)
        reference = reference * torch.tensor([1.4, 1.0], dtype=torch.float64)
        posed = face_vertices(program, index)
        torch.testing.assert_close(
            torch.cdist(posed, posed), torch.cdist(reference, reference)
        )
        rotation = program.transforms[index, :3, :3]
        torch.testing.assert_close(
            rotation.T @ rotation, torch.eye(3, dtype=torch.float64)
        )
        torch.testing.assert_close(
            torch.det(rotation), torch.ones((), dtype=torch.float64)
        )


def test_shared_hinge_edges_stay_connected_after_nonparallel_rotations():
    layout = build_crease_layout(FAN)
    program = pose_program(
        layout, torch.tensor([0.8, -0.7, 1.2], dtype=torch.float64), 1.6
    )

    for parent, child, crease_index in layout.tree:
        endpoints = torch.tensor(layout.creases_uv[crease_index], dtype=torch.float64)
        xy = endpoints * torch.tensor([1.6, 1.0], dtype=torch.float64)
        local = torch.cat((xy, torch.zeros((2, 1)), torch.ones((2, 1))), dim=1).double()
        first = (program.transforms[parent] @ local.T).T
        second = (program.transforms[child] @ local.T).T
        torch.testing.assert_close(first, second, atol=1e-12, rtol=1e-12)

    assert (
        float(sample_program(program, material_lattice()).xyz[..., 2].abs().max()) > 0.1
    )


def test_exterior_material_queries_keep_explicit_invalid_support():
    layout = build_crease_layout(PARALLEL)
    program = pose_program(layout, torch.tensor([0.3, -0.4], dtype=torch.float64), 1.2)
    uv = torch.tensor(
        [[-0.1, 0.5], [1.1, 0.4], [0.5, -0.1], [0.5, 1.1]], dtype=torch.float64
    )
    sampled = sample_program(program, uv)
    assert not bool(sampled.valid.any())
    assert bool((sampled.face_index == -1).all())
    assert not bool(sampled.xyz.any())


def test_angles_and_inferred_aspect_have_correct_gradients():
    layout = build_crease_layout(MIXED)
    angles = torch.tensor([0.5, -0.4], dtype=torch.float64, requires_grad=True)
    aspect = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    uv = torch.tensor([[0.1, 0.9], [0.2, 0.3], [0.7, 0.4]], dtype=torch.float64)

    def evaluate(current_angles, current_aspect):
        pose = pose_program(layout, current_angles, current_aspect)
        return sample_program(pose, uv).xyz

    assert torch.autograd.gradcheck(evaluate, (angles, aspect))


@pytest.mark.parametrize(
    "creases",
    [
        [[[0, 0.5], [1, 0.5]], [[0.5, 0], [0.5, 1]]],
        [[[0.3, 0], [0.3, 1]], [[0.3, 1], [0.3, 0]]],
        [[[0, 0], [1, 0]]],
        [[[0.2, 0.2], [1, 0.7]]],
        [[[0, 0.2], [1.1, 0.8]]],
        [[[0, np.nan], [1, 0.8]]],
        np.empty((2, 0)),
        [[0, 0], [1, 1]],
    ],
)
def test_invalid_or_unsupported_program_topology_is_rejected(creases):
    with pytest.raises(ValueError):
        build_crease_layout(creases)


@pytest.mark.parametrize("aspect", [0, -1, np.nan, np.inf, [1, 2]])
def test_invalid_aspect_is_rejected(aspect):
    layout = build_crease_layout([])

    with pytest.raises(ValueError, match="aspect"):
        pose_program(layout, torch.empty(0, dtype=torch.float64), aspect)


@pytest.mark.parametrize(
    "angles", [torch.tensor([1]), torch.tensor([np.nan]), torch.tensor([0.1, 0.2])]
)
def test_invalid_angles_are_rejected(angles):
    layout = build_crease_layout(PARALLEL[:1])

    with pytest.raises((TypeError, ValueError)):
        pose_program(layout, angles, 1.4)


def test_sampling_rejects_nonfinite_queries_and_corrupt_pose():
    layout = build_crease_layout([])
    pose = pose_program(layout, torch.empty(0, dtype=torch.float64), 1.4)

    with pytest.raises(ValueError, match="finite"):
        sample_program(pose, torch.tensor([[np.nan, 0.2]], dtype=torch.float64))

    with pytest.raises(ValueError, match="pairs"):
        sample_program(pose, torch.tensor(0.2, dtype=torch.float64))

    with pytest.raises(ValueError, match="dtype"):
        sample_program(pose, torch.tensor([[0.2, 0.3]], dtype=torch.float32))

    corrupt = replace(pose, transforms=torch.full_like(pose.transforms, torch.nan))

    with pytest.raises(ValueError, match="finite"):
        sample_program(corrupt, torch.tensor([[0.2, 0.3]], dtype=torch.float64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_fold_program_matches_cpu_and_keeps_full_material_support():
    layout = build_crease_layout(FAN)
    angles = torch.tensor([0.8, -0.7, 1.2], dtype=torch.float64)
    cpu = pose_program(layout, angles, 1.6)
    gpu_angles = angles.cuda().requires_grad_()
    gpu = pose_program(layout, gpu_angles, 1.6)
    uv = material_lattice()
    expected = sample_program(cpu, uv)
    actual = sample_program(gpu, uv.cuda())
    torch.testing.assert_close(actual.xyz.cpu(), expected.xyz)
    assert bool(actual.valid.all())
    actual.xyz.square().mean().backward()
    assert gpu_angles.grad is not None
    assert bool(torch.isfinite(gpu_angles.grad).all())
    assert float(gpu_angles.grad.abs().max()) > 0
