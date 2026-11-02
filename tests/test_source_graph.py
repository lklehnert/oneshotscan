"""Contracts for an independent, permutation-equivariant source graph."""

import inspect

import numpy as np
import pytest
import torch

from oneshotscan.geometry.source_graph import (
    SourceGraphConfig,
    SourceGraphGeometry,
    patch_samples,
    source_graph_loss,
)
from oneshotscan.geometry.source_regions import edge_coordinates, source_regions


def fixture(device="cpu"):
    image = np.full((48, 64, 3), 0.25, dtype=np.float32)
    image[8:40, 12:52] = 0.9
    regions = source_regions(image, region_size=8)
    tensors = (
        torch.from_numpy(image).permute(2, 0, 1)[None],
        torch.from_numpy(regions.points)[None],
        torch.from_numpy(regions.attributes)[None],
        torch.from_numpy(regions.neighbors)[None],
        torch.ones((1, len(regions.points)), dtype=torch.bool),
    )
    return tuple(value.to(device) for value in tensors)


def configuration():
    return SourceGraphConfig(
        image_edge=64,
        region_size=8,
        channels=16,
        blocks=2,
        patch_size=4,
        context_grid=2,
    )


def active_model(device="cpu"):
    torch.manual_seed(25391)
    model = SourceGraphGeometry(configuration()).to(device).eval()

    with torch.no_grad():
        model.uv_head.weight.normal_(0, 0.03)
        model.aspect_head[-1].weight.normal_(0, 0.03)

    return model


def test_initial_geometry_is_an_identity_source_chart_with_unknown_foreground():
    inputs = fixture()
    model = SourceGraphGeometry(configuration())
    outputs = model(*inputs)
    torch.testing.assert_close(outputs["uv"], inputs[1])
    torch.testing.assert_close(outputs["log_aspect"], torch.zeros(1))
    assert outputs["foreground_logits"].shape == inputs[4].shape
    assert all(torch.isfinite(value).all() for value in outputs.values())


def test_source_node_permutation_preserves_geometry_and_global_aspect():
    inputs = fixture()
    model = active_model()
    expected = model(*inputs)
    count = inputs[1].shape[1]
    permutation = torch.randperm(count)
    inverse = torch.argsort(permutation)
    shuffled = (
        inputs[0],
        inputs[1][:, permutation],
        inputs[2][:, permutation],
        inverse[inputs[3][:, permutation]],
        inputs[4][:, permutation],
    )
    actual = model(*shuffled)
    torch.testing.assert_close(
        actual["uv"][:, inverse], expected["uv"], atol=2e-6, rtol=2e-5
    )
    torch.testing.assert_close(
        actual["foreground_logits"][:, inverse],
        expected["foreground_logits"],
        atol=2e-6,
        rtol=2e-5,
    )
    torch.testing.assert_close(
        actual["log_aspect"], expected["log_aspect"], atol=2e-6, rtol=2e-5
    )


def test_padding_does_not_change_real_nodes_or_pooled_context():
    inputs = fixture()
    model = active_model()
    expected = model(*inputs)
    count = inputs[1].shape[1]
    padded = [inputs[0]]

    for value in inputs[1:]:
        zeros = torch.zeros_like(value[:, :7])
        padded.append(torch.cat((value, zeros), dim=1))

    actual = model(*padded)
    torch.testing.assert_close(actual["uv"][:, :count], expected["uv"])
    torch.testing.assert_close(actual["log_aspect"], expected["log_aspect"])


def test_patch_sampling_uses_exact_integer_pixel_centers():
    row, column = np.indices((24, 32))
    image = np.stack((column / 32, row / 24, (column + row) / 56), axis=-1)
    pixels = np.array([[2, 3], [11, 7], [30, 22]])
    points = torch.tensor(
        edge_coordinates(pixels, image.shape[:2]), dtype=torch.float32
    )
    tensor = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)[None]
    measured = patch_samples(tensor, points[None], 1)
    expected = torch.tensor(image[pixels[:, 1], pixels[:, 0]], dtype=torch.float32)[
        None
    ]
    torch.testing.assert_close(measured, expected, atol=1e-7, rtol=1e-6)


def test_all_branches_receive_finite_gradients_without_coordinate_sampler_backward():
    inputs = fixture()
    model = active_model().train()
    labels = inputs[1] * 1.2 - 0.1
    foreground = torch.ones_like(inputs[4])
    prediction = model(*inputs)
    loss, terms = source_graph_loss(
        prediction, labels, foreground, inputs[4], torch.tensor([0.3])
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert set(terms) == {
        "forward_material_uv_l2",
        "foreground_bce",
        "absolute_log_aspect",
    }
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert all(not value.requires_grad for value in inputs)


def test_inference_has_no_geometry_labels_queries_or_old_mapper():
    parameters = list(inspect.signature(SourceGraphGeometry.forward).parameters)
    assert parameters == [
        "self",
        "image",
        "points",
        "attributes",
        "neighbors",
        "node_mask",
    ]
    model = SourceGraphGeometry(configuration())
    assert not any(
        isinstance(layer, (torch.nn.Conv2d, torch.nn.MultiheadAttention))
        for layer in model.modules()
    )
    assert not any("coarse" in name for name in model.state_dict())


def test_safe_checkpoint_and_trace_replay_nontrivial_graph_outputs(tmp_path):
    inputs = fixture()
    model = active_model()
    path = tmp_path / "source-graph.pt"
    torch.save(
        {"configuration": model.config.to_dict(), "model": model.state_dict()}, path
    )
    payload = torch.load(path, weights_only=True)
    restored = SourceGraphGeometry(SourceGraphConfig(**payload["configuration"]))
    restored.load_state_dict(payload["model"], strict=True)
    restored.eval()
    traced = torch.jit.trace(restored, inputs, strict=False)
    expected = model(*inputs)

    for outputs in (restored(*inputs), traced(*inputs)):
        for name in expected:
            torch.testing.assert_close(outputs[name], expected[name])


@pytest.mark.parametrize(
    "field,value",
    [("blocks", 0), ("channels", True), ("region_size", 2), ("neighbor_count", 3)],
)
def test_invalid_graph_configurations_are_rejected(field, value):
    with pytest.raises(ValueError):
        SourceGraphConfig(**{field: value})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_deterministic_forward_and_backward():
    original = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = active_model("cuda").train()
        inputs = fixture("cuda")
        output = model(*inputs)
        loss, _ = source_graph_loss(
            output,
            inputs[1] + 0.01,
            inputs[4],
            inputs[4],
            torch.tensor([0.2], device="cuda"),
        )
        loss.backward()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
    finally:
        torch.use_deterministic_algorithms(original)
