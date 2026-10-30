import numpy as np
import pytest
import torch

from oneshotscan.evaluation.state_space_training import (
    balanced_groups,
    canonical,
    geometry_loss,
    training_target,
)


def test_training_target_retains_full_page_and_material_ratio():
    y, x = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    xy = np.stack((x * 400 + 100, y * 500 + 50), axis=-1)
    xyz = np.stack((x * 2, y * 3, x * 0), axis=-1)
    grid, aspect = training_target(np.zeros((640, 640, 3)), xy, xyz, (17, 13))
    np.testing.assert_allclose(grid[:, 0, 0], 2 * (xy[0, 0] + 0.5) / 640 - 1, atol=1e-7)
    np.testing.assert_allclose(
        grid[:, -1, -1], 2 * (xy[-1, -1] + 0.5) / 640 - 1, atol=1e-7
    )
    assert np.exp(aspect) == pytest.approx(2 / 3)


def test_target_rotation_changes_material_axes_consistently():
    y, x = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7), indexing="ij")
    xy = np.stack((y * 400 + 100, 550 - x * 500), axis=-1)
    xyz = np.stack((x * 2, y * 3, x * 0), axis=-1)
    grid, aspect = training_target(np.zeros((640, 640, 3)), xy, xyz, (17, 13))
    assert np.exp(aspect) == pytest.approx(3 / 2)
    assert grid[0, 0, 0] < grid[0, 0, -1]
    assert grid[1, 0, 0] < grid[1, -1, 0]


def test_full_node_tail_edges_and_differences_have_gradients():
    grid = torch.zeros(2, 2, 89, 61, requires_grad=True)
    aspect = torch.zeros(2, requires_grad=True)
    target = torch.full_like(grid, 0.01)
    loss, terms, distances = geometry_loss(
        {"grid": grid, "log_aspect": aspect}, target, torch.ones(2) * 0.1
    )
    loss.backward()
    assert set(terms) == {"node", "tail", "edge", "differential", "aspect"}
    assert distances.shape == (2, 89, 61)
    assert (grid.grad.abs().sum(dim=1) > 0).all()
    assert (aspect.grad.abs() > 0).all()


def test_zero_geometry_error_has_finite_zero_gradients():
    grid = torch.zeros(2, 2, 17, 13, requires_grad=True)
    aspect = torch.zeros(2, requires_grad=True)
    loss, _, _ = geometry_loss(
        {"grid": grid, "log_aspect": aspect}, grid.detach(), aspect.detach()
    )
    loss.backward()
    assert loss == 0
    assert torch.isfinite(grid.grad).all()


def test_balancing_keeps_only_the_two_permitted_sources():
    groups = balanced_groups(
        [
            {"source_dataset": "doc3d"},
            {"source_dataset": "uvdoc-raw"},
            {"source_dataset": "doc3d"},
        ]
    )
    assert groups == [[0, 2], [1]]

    with pytest.raises(ValueError):
        balanced_groups([{"source_dataset": "external"}])


def test_resume_identity_handles_json_tuple_roundtrip():
    assert canonical({"shape": (89, 61)}) == canonical({"shape": [89, 61]})


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA runtime required"
            ),
        ),
    ],
)
def test_checkpoint_replays_optimizer_and_all_used_random_streams(tmp_path, device):
    from types import SimpleNamespace

    from oneshotscan.evaluation.state_space_training import (
        checkpoint_state,
        configure_runtime,
    )
    from oneshotscan.geometry.selective_scan import StateGeometry, StateGeometryConfig

    configure_runtime(6143, device)
    config = StateGeometryConfig(width=8, depth=2, grid_hw=(17, 13))
    model = StateGeometry(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    generator = np.random.default_rng(6144)
    pages = SimpleNamespace(rng=np.random.default_rng(6143))

    def draw_batch():
        source_choice = generator.integers(0, 2111, size=2)
        image = pages.rng.random((2, 32, 32, 3), dtype=np.float32)
        image = torch.from_numpy(image).permute(0, 3, 1, 2)
        image = image + torch.rand(image.shape) * 0.01
        target = torch.rand(2, 2, 17, 13, device=device) * 0.8 - 0.4
        aspect = torch.rand(2, device=device) * 0.2
        return source_choice, image.to(device), target, aspect

    def update(active_model, active_optimizer, batch):
        _, image, target, aspect = batch
        prediction = active_model(image)
        loss, _, _ = geometry_loss(prediction, target, aspect)
        active_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(active_model.parameters(), 5.0)
        active_optimizer.step()
        return loss.detach()

    update(model, optimizer, draw_batch())
    identity = {"schema": "checkpoint replay fixture", "seed": 6143}
    state = checkpoint_state(
        model,
        optimizer,
        identity,
        1,
        generator,
        pages,
        {"doc3d-training-example", "uvdoc-training-example"},
        4,
    )
    checkpoint_path = tmp_path / "last.pt"
    torch.save(state, checkpoint_path)
    expected_batch = draw_batch()
    expected_loss = update(model, optimizer, expected_batch)
    expected_parameters = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    expected_optimizer = optimizer.state_dict()

    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    recovered_model = (
        StateGeometry(StateGeometryConfig(**loaded["config"])).to(device).train()
    )
    recovered_model.load_state_dict(loaded["model"], strict=True)
    recovered_optimizer = torch.optim.AdamW(recovered_model.parameters(), lr=0.0003)
    recovered_optimizer.load_state_dict(loaded["optimizer"])
    generator.bit_generator.state = loaded["generator"]
    pages.rng.bit_generator.state = loaded["composition_rng"]
    torch.set_rng_state(loaded["torch_rng"])

    if device == "cuda":
        assert loaded["cuda_rng"]
        torch.cuda.set_rng_state_all(loaded["cuda_rng"])

    recovered_batch = draw_batch()
    np.testing.assert_array_equal(recovered_batch[0], expected_batch[0])

    for recovered, expected in zip(
        recovered_batch[1:], expected_batch[1:], strict=True
    ):
        torch.testing.assert_close(recovered, expected, rtol=0, atol=0)

    recovered_loss = update(recovered_model, recovered_optimizer, recovered_batch)
    torch.testing.assert_close(recovered_loss, expected_loss, rtol=0, atol=0)

    for name, parameter in recovered_model.state_dict().items():
        torch.testing.assert_close(parameter, expected_parameters[name], rtol=0, atol=0)

    actual_optimizer = recovered_optimizer.state_dict()
    assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]

    for index, moments in actual_optimizer["state"].items():
        for name, value in moments.items():
            torch.testing.assert_close(
                value, expected_optimizer["state"][index][name], rtol=0, atol=0
            )

    assert loaded["step"] == 1
    assert loaded["compositions"] == 4
    assert loaded["identity"] == identity
    assert loaded["seen_ids"] == ["doc3d-training-example", "uvdoc-training-example"]


def test_resume_refuses_changed_identity_before_loading_dataset(tmp_path, monkeypatch):
    import json

    from oneshotscan.evaluation import state_space_training

    output = tmp_path / "training"
    output.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": []}))
    torch.save({"identity": {"schema": "foreign checkpoint"}}, output / "last.pt")

    def refuse_dataset_access(*args, **kwargs):
        raise AssertionError("A mismatched resume accessed the dataset")

    monkeypatch.setattr(state_space_training, "RGBPages", refuse_dataset_access)

    with pytest.raises(
        ValueError, match="Resume configuration, source or manifest identity changed"
    ):
        state_space_training.train(
            manifest,
            output,
            steps=2,
            image_edge=32,
            batch_size=1,
            accumulation=1,
            width=8,
            depth=1,
            device="cpu",
            resume=True,
        )
