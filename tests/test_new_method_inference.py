"""Inference, physical-gradient and source-replay controls for fresh ML methods."""

from dataclasses import replace
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from oneshotscan.data.training_state import experiment_identity
from oneshotscan.evaluation.photo_geometry import score_geometry, unit_lattice
from oneshotscan.geometry.differentiable_ribbon import (
    project_ribbon,
    ribbon_parameters,
    rotation_matrix,
)
from oneshotscan.geometry.flow_matching import GeometryFlow
from oneshotscan.geometry.heuristic_evidence import PageEvidence
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.geometry.ribbon_geometry import RibbonCamera
from oneshotscan.pipeline import flow_scanner
from oneshotscan.pipeline.energy_scanner import (
    optimize_ribbon_energy,
    render_ribbon_result,
)
from oneshotscan.pipeline.geometry_result import render_geometry_prediction
from oneshotscan.pipeline.new_method_assets import load_new_method


def camera(*, rotation=None):
    return RibbonCamera(
        np.array([0.12, -0.23, 0.07]) if rotation is None else np.asarray(rotation),
        np.array([0.03, -0.04, 2.1]),
        280.0,
        1.4,
        np.array([0.0, 0.3, -0.2, 0.15]),
        (400, 320),
    )


def evidence_for(model):
    along = np.linspace(0, 1, 49)
    sides = (
        model.project(np.column_stack((along, np.zeros_like(along)))),
        model.project(np.column_stack((np.ones_like(along), along))),
        model.project(np.column_stack((along, np.ones_like(along)))),
        model.project(np.column_stack((np.zeros_like(along), along))),
    )
    corners = model.project(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    contour = np.concatenate((sides[0], sides[1], sides[2][::-1], sides[3][::-1]))
    mask = np.zeros(model.image_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 1)
    return PageEvidence(corners, sides, contour, mask.astype(bool), (), {})


@pytest.mark.parametrize("rotation", [[0, 0, 0], [0.12, -0.23, 0.07]])
def test_differentiable_ribbon_matches_classical_projection(rotation):
    model = camera(rotation=rotation)
    uv = torch.from_numpy(unit_lattice((21, 17)))
    parameters = ribbon_parameters(model, dtype=torch.float64)
    actual, depth = project_ribbon(parameters, uv, model.image_hw, strips=4)
    np.testing.assert_allclose(actual.numpy(), model.project(uv.numpy()), atol=1e-10)
    np.testing.assert_allclose(
        depth.numpy(), model.camera_points(uv.numpy())[..., 2], atol=1e-12
    )


@pytest.mark.parametrize(
    "replacement",
    [
        {"angles": np.array([0.1, 0.3, -0.2, 0.15])},
        {"focal": 0.0},
        {"height": -1.0},
        {"translation": np.array([0.0, 0.0, -1.0])},
    ],
)
def test_physical_encoder_rejects_unsupported_gauge_or_parameters(replacement):
    model = replace(camera(), **replacement)

    with pytest.raises(ValueError, match="gauge"):
        ribbon_parameters(model)


def test_zero_rotation_has_finite_derivatives():
    vector = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    matrix = rotation_matrix(vector)
    torch.testing.assert_close(matrix, torch.eye(3, dtype=torch.float64))
    matrix[0, 1].backward()
    assert torch.isfinite(vector.grad).all()
    assert vector.grad.abs().sum() > 0


def test_ribbon_parameter_gradient_matches_finite_differences():
    model = camera()
    parameters = ribbon_parameters(model, dtype=torch.float64).requires_grad_()
    uv = torch.tensor([[0.13, 0.17], [0.62, 0.73]], dtype=torch.float64)
    projected, _ = project_ribbon(parameters, uv, model.image_hw, strips=4)
    objective = projected.square().mean()
    derivative = torch.autograd.grad(objective, parameters)[0]
    finite = []

    for index in range(len(parameters)):
        offset = torch.zeros_like(parameters)
        offset[index] = 1e-6
        plus, _ = project_ribbon(
            parameters.detach() + offset, uv, model.image_hw, strips=4
        )
        minus, _ = project_ribbon(
            parameters.detach() - offset, uv, model.image_hw, strips=4
        )
        finite.append(float((plus.square().mean() - minus.square().mean()) / 2e-6))

    torch.testing.assert_close(
        derivative, torch.tensor(finite, dtype=torch.float64), atol=1e-4, rtol=1e-6
    )


@pytest.mark.parametrize("shape", [(1080, 1920), (1920, 1080), (317, 511)])
def test_letterbox_inverse_is_native_pixel_center_exact(shape):
    image = np.full((*shape, 3), 0.5017, dtype=np.float32)
    _, receipt = flow_scanner.letterbox_rgb(image, 640)
    points = np.array([[0, 0], [shape[1] - 1, shape[0] - 1], [123.25, 207.125]])
    fitted = np.array(receipt["fitted_hw"])[::-1]
    original = np.array(shape)[::-1]
    offset = np.array(receipt["offset_hw"])[::-1]
    canvas = (points + 0.5) * fitted / original - 0.5 + offset
    normalized = (canvas + 0.5) * 2 / 640 - 1
    recovered = flow_scanner.unletterbox_coordinates(normalized, receipt)
    np.testing.assert_allclose(recovered, points, atol=1e-10)


def checkpoint_fixture(path, *, bad_source=False, step=1):
    model = GeometryFlow(width=16, embedding=32, condition_channels=16)
    package = Path(__file__).resolve().parents[1] / "src/oneshotscan"
    digest = hashlib.sha256(
        (package / "geometry/flow_matching.py").read_bytes()
    ).hexdigest()
    metadata = {
        "method": "geometry-flow",
        "model_config": model.config,
        "steps": 1,
        "input_size": 64,
        "target_grid_hw": [9, 7],
        "training_captures": 0,
        "unit_test_fixture": True,
        "source_sha256": {"geometry/flow_matching.py": "bad" if bad_source else digest},
    }
    torch.save(
        {
            "schema": "oneshotscan-fresh-geometry-model-v1",
            "metadata": metadata,
            "identity": experiment_identity(metadata),
            "model": model.state_dict(),
            "step": step,
        },
        path,
    )


def test_completed_checkpoint_loader_freezes_inference_weights(tmp_path):
    path = tmp_path / "fixture.pt"
    checkpoint_fixture(path)
    model, receipt = load_new_method(path, method="geometry-flow", device="cpu")
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())
    assert receipt["optimizer_steps"] == 1


@pytest.mark.parametrize("bad_source,step", [(True, 1), (False, 0)])
def test_checkpoint_loader_rejects_changed_source_and_unfinished_steps(
    tmp_path, bad_source, step
):
    path = tmp_path / "fixture.pt"
    checkpoint_fixture(path, bad_source=bad_source, step=step)

    with pytest.raises(
        ValueError, match="implementation differs|completed fresh-method"
    ):
        load_new_method(path, method="geometry-flow", device="cpu")


def test_flow_pipeline_preserves_complete_native_source_replay(tmp_path, monkeypatch):
    path = tmp_path / "fixture.pt"
    checkpoint_fixture(path)
    source = (
        np.random.default_rng(337).uniform(0.1, 0.9, (256, 128, 3)).astype(np.float32)
    )
    grid = unit_lattice((9, 7)) * [88, 232] + [20, 12]
    _, transform = flow_scanner.letterbox_rgb(source, 64)
    fitted = np.asarray(transform["fitted_hw"])[::-1]
    offset = np.asarray(transform["offset_hw"])[::-1]
    canvas = (grid + 0.5) * fitted / [128, 256] - 0.5 + offset
    normalized = (canvas + 0.5) * 2 / 64 - 1

    def sample(*arguments, **keywords):
        return (
            torch.from_numpy(normalized).permute(2, 0, 1)[None].float(),
            torch.tensor([np.log(88 / 232)]).float(),
        )

    monkeypatch.setattr(flow_scanner, "sample_geometry", sample)
    scanner = flow_scanner.FlowGeometryScanner(path, steps=2)
    result = scanner.scan(source)
    replay = resample_bilinear_tiled(source, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)
    xyz = np.dstack((unit_lattice((9, 7)) * [88, 232], np.zeros((9, 7))))
    record, _ = score_geometry(result, source, result["boundary"]["mask"], grid, xyz)
    assert record["source_pixel_replay_exact"] is True
    assert record["map_error_source_px"]["p95"] < 1e-3


def test_renderer_preserves_unsupported_cells():
    source = np.full((200, 180, 3), 0.8, dtype=np.float32)
    grid = unit_lattice((5, 5)) * [140, 160] + [20, 20]
    grid[2, 2] = [170, 190]
    result = render_geometry_prediction(
        source,
        grid,
        140 / 160,
        diagnostics={"timing_ms": {"geometry_total": 1.0}},
    )
    assert 0 < result["restoration"].backward.valid.mean() < 1


def test_constant_patch_score_cannot_claim_an_improving_geometry_update():
    class ConstantScore(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, patches):
            return patches.mean(dim=(-3, -2, -1)) * 0 + self.anchor

    model = camera(rotation=[0, 0, 0])
    evidence = evidence_for(model)
    source = (
        np.random.default_rng(701)
        .uniform(0.1, 0.95, (*model.image_hw, 3))
        .astype(np.float32)
    )
    selected, diagnostics = optimize_ribbon_energy(
        ConstantScore(), source, model, evidence, steps=2
    )
    assert selected is model
    assert diagnostics["fit_patch_count"] >= 4
    assert diagnostics["held_out_patch_count"] >= 4
    assert diagnostics["used_update"] is False
    result = render_ribbon_result(
        source, selected, evidence, diagnostics={"timing_ms": {"geometry_total": 1.0}}
    )
    replay = resample_bilinear_tiled(source, result["restoration"].backward)
    np.testing.assert_array_equal(replay.image, result["restoration"].result.image)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_physical_projection_has_finite_gradients():
    model = camera(rotation=[0, 0, 0])
    parameters = ribbon_parameters(model, device="cuda").requires_grad_()
    uv = torch.rand(50, 2, device="cuda")
    projected, depth = project_ribbon(parameters, uv, model.image_hw, strips=4)
    projected.square().mean().backward()
    assert (depth > 0).all()
    assert torch.isfinite(parameters.grad).all()
