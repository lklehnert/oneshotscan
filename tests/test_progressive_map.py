import pytest
import torch

from oneshotscan.geometry.dense_map import load_dense_checkpoint
from oneshotscan.geometry.latent_query import sample_latent_field
from oneshotscan.geometry.map_training import (
    create_geometry_model,
    mapping_loss,
    save_geometry_checkpoint,
)
from oneshotscan.geometry.progressive_map import (
    ProgressiveMap,
    ProgressiveMapConfig,
    convex_upsample_residual,
    sample_convex_residual,
    unit_grid,
)
from oneshotscan.pipeline.scanner import grid_backend_name


def small_model():
    return ProgressiveMap(
        ProgressiveMapConfig(
            input_size=128,
            grid_rows=13,
            grid_cols=9,
            base_channels=16,
            hidden_channels=32,
            iterations=3,
        )
    )


@pytest.mark.parametrize("factor", [1, 2, 8])
def test_sparse_convex_sampling_matches_dense_values_and_gradients(factor):
    generator = torch.Generator().manual_seed(512)
    residual = torch.randn(2, 5, 4, 3, generator=generator, dtype=torch.float64)
    logits = torch.randn(
        2, 9 * factor * factor, 4, 3, generator=generator, dtype=torch.float64
    )
    queries = torch.cat(
        (
            unit_grid(7, 5).flatten(2).transpose(1, 2).double(),
            torch.rand(1, 17, 2, generator=generator, dtype=torch.float64),
        ),
        dim=1,
    )
    dense_residual = residual.clone().requires_grad_()
    dense_logits = logits.clone().requires_grad_()
    dense = sample_latent_field(
        convex_upsample_residual(dense_residual, dense_logits, factor=factor), queries
    )
    sparse_residual = residual.clone().requires_grad_()
    sparse_logits = logits.clone().requires_grad_()
    sparse = sample_convex_residual(
        sparse_residual, sparse_logits, queries, factor=factor
    )
    torch.testing.assert_close(sparse, dense, atol=2e-15, rtol=2e-15)

    weights = torch.rand(*dense.shape, generator=generator, dtype=torch.float64)
    (dense * weights).sum().backward()
    (sparse * weights).sum().backward()
    torch.testing.assert_close(
        sparse_residual.grad, dense_residual.grad, atol=2e-14, rtol=2e-14
    )
    torch.testing.assert_close(
        sparse_logits.grad, dense_logits.grad, atol=2e-14, rtol=2e-14
    )


def test_convex_upsampling_preserves_translation_at_all_page_edges():
    residual = torch.tensor([0.13, -0.17, 0.02]).view(1, 3, 1, 1).expand(2, 3, 5, 7)
    logits = torch.randn(2, 9 * 8 * 8, 5, 7)
    fine = convex_upsample_residual(residual, logits)
    expected = residual[:, :, :1, :1].expand_as(fine)
    torch.testing.assert_close(fine, expected, atol=6e-8, rtol=0)


def test_progressive_identity_and_background_isolation():
    model = small_model().eval()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 10:118, 12:116] = 1
    changed = rgb * mask + torch.rand_like(rgb) * (1 - mask)

    with torch.no_grad():
        stages = model.training_predictions(rgb, mask)
        xy, shape = model(rgb, mask)
        other_xy, other_shape = model(changed, mask)

    assert len(stages) == model.config.iterations

    for stage in stages:
        assert stage.shape == (2, 5, 13, 9)
        torch.testing.assert_close(stage[:, :2], model.material.expand(2, -1, -1, -1))
        torch.testing.assert_close(stage[:, 2:], torch.zeros_like(stage[:, 2:]))

    torch.testing.assert_close(xy, stages[-1][:, :2], rtol=0, atol=0)
    torch.testing.assert_close(shape, stages[-1][:, 2:], rtol=0, atol=0)
    torch.testing.assert_close(xy, other_xy, rtol=0, atol=0)
    torch.testing.assert_close(shape, other_shape, rtol=0, atol=0)
    description = model.describe_mapping()
    assert not description["global_image_vector_used"]
    assert not description["frozen_coarse_model_used"]
    assert not description["annotation_inputs_used"]
    assert description["feature_warping_each_iteration"]
    assert description["rgb_encoder_evaluations"] == 1


def test_rgb_encoder_runs_once_for_multiple_geometry_updates():
    model = small_model()
    calls = []
    handle = model.encoder.register_forward_hook(lambda *args: calls.append(1))

    try:
        model.training_predictions(
            torch.rand(1, 3, 128, 128), torch.ones(1, 1, 128, 128)
        )
    finally:
        handle.remove()

    assert calls == [1]


def test_geometry_outputs_are_not_clipped_to_the_image_boundary():
    model = small_model().eval()

    with torch.no_grad():
        model.delta[-1].bias[0] = 10
        xy, _ = model(torch.rand(1, 3, 128, 128), torch.ones(1, 1, 128, 128))

    assert float(xy[:, 0, :, -1].min()) > 1.14
    torch.testing.assert_close(xy[:, 1], model.material[:, 1], atol=1e-6, rtol=0)


def test_deep_supervision_reaches_the_encoder_and_upsampling_weights():
    torch.manual_seed(743)
    model = small_model()

    with torch.no_grad():
        model.delta[-1].weight.normal_(0, 0.002)

    material = model.material
    batch = {
        "canonical_xy": (0.1 + 0.8 * material).permute(0, 2, 3, 1),
        "canonical_xyz": torch.cat(
            (material - 0.5, torch.zeros_like(material[:, :1])), dim=1
        ).permute(0, 2, 3, 1),
        "unit_to_photo": torch.eye(3)[None],
        "photo_hw": torch.tensor([[128, 128]]),
    }
    stages = model.training_predictions(
        torch.rand(1, 3, 128, 128), torch.ones(1, 1, 128, 128)
    )

    for stage in stages:
        stage.retain_grad()

    loss, _ = mapping_loss(stages, batch, topology_weight=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(stage.grad.abs().sum() > 0 for stage in stages)

    for module in (model.encoder, model.recurrent, model.upsampling):
        gradients = [
            value.grad for value in module.parameters() if value.grad is not None
        ]
        assert gradients
        assert all(torch.isfinite(value).all() for value in gradients)
        assert sum(float(value.abs().sum()) for value in gradients) > 0


def test_progressive_checkpoint_roundtrip_and_training_dispatch(tmp_path):
    model = small_model().eval()
    checkpoint = tmp_path / "progressive.pt"
    save_geometry_checkpoint(checkpoint, model, {"test": "spatial recurrence"})
    restored, metadata = load_dense_checkpoint(checkpoint)
    assert type(restored) is ProgressiveMap
    assert restored.config == model.config
    assert metadata == {"test": "spatial recurrence"}

    for name, expected in model.state_dict().items():
        torch.testing.assert_close(
            restored.state_dict()[name], expected, rtol=0, atol=0
        )

    created = create_geometry_model(
        "progressive",
        input_size=128,
        dense_channels=16,
        hidden_channels=64,
        iterations=3,
    )
    assert type(created) is ProgressiveMap
    assert created.config.hidden_channels == 64
    assert created.config.iterations == 3
    assert created.config.grid_hw == (177, 121)
    assert "spatial recurrent" in grid_backend_name("progressive")


@pytest.mark.parametrize(
    "arguments",
    [
        {"iterations": 1},
        {"iterations": 17},
        {"iterations": True},
        {"input_size": 130},
        {"grid_rows": 1},
        {"base_channels": 8},
        {"hidden_channels": 24},
        {"maximum_step": float("nan")},
        {"maximum_step": 0},
    ],
)
def test_invalid_progressive_configuration_is_rejected(arguments):
    with pytest.raises(ValueError):
        ProgressiveMapConfig(**arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"coarse_checkpoint": "unused.pt"},
        {"coordinate_channels": True},
        {"attention_layers": 4},
    ],
)
def test_incompatible_architecture_settings_are_rejected(arguments):
    with pytest.raises(ValueError):
        create_geometry_model("progressive", **arguments)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_progressive_cuda_backward_is_deterministic():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(743)
        model = small_model().cuda()
        rgb = torch.rand(1, 3, 128, 128, device="cuda")
        mask = torch.ones(1, 1, 128, 128, device="cuda")
        gradients = []

        for _ in range(2):
            model.zero_grad(set_to_none=True)
            stages = model.training_predictions(rgb, mask)
            sum(stage.square().mean() for stage in stages).backward()
            gradients.append(model.delta[-1].weight.grad.detach().clone())

        torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
        assert torch.isfinite(gradients[0]).all()
    finally:
        torch.use_deterministic_algorithms(previous)
