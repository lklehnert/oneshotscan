"""Fine spatial geometry must preserve the public photo/query contract."""

from dataclasses import replace

import pytest
import torch

from oneshotscan.geometry.forward_query import (
    ForwardQueryConfig,
    ImageToPaperNet,
    load_forward_checkpoint,
    save_forward_checkpoint,
)
from oneshotscan.geometry.forward_training import (
    forward_training_loss,
    initialize_forward,
)
from oneshotscan.geometry.latent_query import material_queries


def compact_config(**options):
    return ForwardQueryConfig(
        input_size=128,
        boundary_latent=8,
        image_latent=32,
        hidden=16,
        fourier_bands=2,
        **options,
    )


def inputs():
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 9:120, 12:116] = 1
    queries = torch.rand(2, 47, 2)
    return rgb, mask, queries


def test_spatial_branch_preserves_warm_start_and_caches_a_coordinate_field(tmp_path):
    torch.manual_seed(317)
    original = ImageToPaperNet(compact_config()).eval()
    checkpoint = tmp_path / "original.pt"
    save_forward_checkpoint(checkpoint, original, {})
    refined = ImageToPaperNet(compact_config(spatial_refinement=True)).eval()
    initialize_forward(refined, checkpoint)
    rgb, mask, queries = inputs()
    calls = []
    handle = refined.spatial_refiner.register_forward_hook(
        lambda *args: calls.append(1)
    )

    with torch.inference_mode():
        expected = original(rgb, mask, queries)
        chunked = refined.query_chunks(rgb, mask, queries, chunk_size=5)

    handle.remove()
    assert len(calls) == 1

    for actual, reference in zip(chunked, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=2e-7)

    with torch.inference_mode():
        encoded = refined.encode(rgb, mask)
        changed = refined.encode(torch.where(mask.bool(), rgb, 1 - rgb), mask)

    assert len(encoded) == 3
    assert encoded[2].shape == (2, 5, 64, 64)
    assert encoded[2].count_nonzero() == 0

    for actual, reference in zip(changed, encoded, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    with pytest.raises(ValueError, match="dimensions"):
        replace(refined.config, spatial_refinement=1)


def test_spatial_refinement_learns_local_geometry_and_round_trips(tmp_path):
    torch.manual_seed(139)
    model = ImageToPaperNet(compact_config(spatial_refinement=True))
    rgb, mask, queries = inputs()
    target_uv = queries + 0.03 * torch.sin(queries * 9)
    target_shape = torch.cat((target_uv - 0.5, target_uv[..., :1] * 0.1), -1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        uv, shape = model(rgb, mask, queries)
        loss = (uv - target_uv).square().mean()
        loss = loss + (shape - target_shape).square().mean()
        loss.backward()
        optimizer.step()

    for component in (
        model.spatial_refiner.condition,
        model.spatial_refiner.context,
        model.spatial_refiner.up_eighth,
        model.spatial_refiner.up_quarter,
        model.spatial_refiner.up_half,
        model.spatial_refiner.head,
        model.boundary_encoder,
        model.image_encoder,
    ):
        assert all(p.grad is not None for p in component.parameters())
        assert all(torch.isfinite(p.grad).all() for p in component.parameters())
        assert sum(float(p.grad.abs().sum()) for p in component.parameters()) > 0

    model.eval()
    checkpoint = tmp_path / "refined.pt"
    save_forward_checkpoint(checkpoint, model, {"training_sources": ["doc3d", "uvdoc"]})
    recovered, _ = load_forward_checkpoint(checkpoint)

    with torch.inference_mode():
        original = model(rgb, mask, queries)
        restored = recovered.query_chunks(rgb, mask, queries, chunk_size=11)

    for actual, expected in zip(restored, original, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_spatial_coordinate_loss_has_deterministic_finite_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    torch.manual_seed(313)
    model = ImageToPaperNet(compact_config(spatial_refinement=True)).to(device)
    uv = material_queries((128, 128)).reshape(1, 128, 128, 2)
    batch = {
        "image": torch.rand(1, 3, 128, 128),
        "mask": torch.ones(1, 1, 128, 128),
        "label_support": torch.ones(1, 1, 128, 128, dtype=torch.bool),
        "material_uv": uv.permute(0, 3, 1, 2),
        "canonical_xy": uv * 319,
        "canonical_xyz": torch.cat((uv - 0.5, uv[..., :1] * 0), -1),
    }
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        loss, _ = forward_training_loss(
            model,
            batch,
            torch.rand(1, 31, 2) * 0.7 + 0.1,
            device=device,
            loss_mode="jacobian",
        )
        loss.backward()
    finally:
        torch.use_deterministic_algorithms(previous)

    assert torch.isfinite(loss)
    assert torch.isfinite(model.spatial_refiner.head.weight.grad).all()
    assert model.spatial_refiner.head.weight.grad.abs().sum() > 0
