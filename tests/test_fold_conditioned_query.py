"""Regressions for RGB-predicted folds and coordinate-only supervision."""

from dataclasses import replace
import importlib.util
import io
from pathlib import Path
import zipfile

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


def test_third_encoder_receives_rgb_predictions_and_keeps_detector_frozen(tmp_path):
    torch.manual_seed(711)
    model = ImageToPaperNet(compact_config(pyramid_context=True, fold_latent=16))
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 12:116, 10:119] = 1
    queries = torch.rand(2, 53, 2)
    uv, shape = model(rgb, mask, queries)
    loss = (uv - queries * 0.9).square().mean() + shape.square().mean()
    loss.backward()

    for component in (
        model.fold_encoder,
        model.boundary_encoder,
        model.image_encoder,
        model.fine_projection,
        model.fold_projection,
    ):
        assert all(p.grad is not None for p in component.parameters())
        assert all(torch.isfinite(p.grad).all() for p in component.parameters())
        assert sum(float(p.grad.abs().sum()) for p in component.parameters()) > 0

    assert all(not p.requires_grad for p in model.fold_detector.parameters())
    assert all(p.grad is None for p in model.fold_detector.parameters())
    calls = []
    hook = model.fold_detector.register_forward_hook(lambda *args: calls.append(1))
    detector_state = {
        name: value.detach().clone()
        for name, value in model.fold_detector.state_dict().items()
    }
    model.train()
    assert not model.fold_detector.training
    model(rgb, mask, queries)

    for name, value in model.fold_detector.state_dict().items():
        torch.testing.assert_close(value, detector_state[name], rtol=0, atol=0)

    model.eval()

    with torch.inference_mode():
        direct = model(rgb, mask, queries)
        chunked = model.query_chunks(rgb, mask, queries, chunk_size=7)
        changed = model.encode(torch.where(mask.bool(), rgb, 1 - rgb), mask)
        original = model.encode(rgb, mask)

    hook.remove()
    assert len(calls) == 5

    for actual, expected in zip(chunked, direct, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)

    for actual, expected in zip(changed, original, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    path = tmp_path / "fold-query.pt"
    save_forward_checkpoint(path, model, {"training_sources": ["doc3d", "uvdoc"]})
    restored, _ = load_forward_checkpoint(path)

    with torch.inference_mode():
        for actual, expected in zip(restored(rgb, mask, queries), direct, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_multiscale_loss_trains_geometry_without_changing_capture_inputs(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    torch.manual_seed(37)
    model = ImageToPaperNet(compact_config(pyramid_context=True)).to(device)
    uv = material_queries((128, 128)).reshape(1, 128, 128, 2)
    batch = {
        "image": torch.rand(1, 3, 128, 128),
        "mask": torch.ones(1, 1, 128, 128),
        "material_uv": uv.permute(0, 3, 1, 2),
        "canonical_xyz": torch.cat((uv, uv[..., :1] * 0), -1),
        "canonical_xy": uv * 319,
    }
    loss, metrics = forward_training_loss(
        model,
        batch,
        torch.rand(1, 41, 2) * 0.8 + 0.05,
        device=device,
        loss_mode="jacobian",
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert metrics["normalized_derivative"] >= 0
    assert metrics["source_cycle"] >= 0
    assert model.image_encoder.blocks[0].features[0].weight.grad.abs().sum() > 0


def test_old_checkpoint_warm_start_preserves_weights_and_records_new_branch(tmp_path):
    original = ImageToPaperNet(compact_config())
    path = tmp_path / "old.pt"
    save_forward_checkpoint(path, original, {})
    extended = ImageToPaperNet(compact_config(pyramid_context=True, fold_latent=16))
    copied = initialize_forward(extended, path)
    assert "image_encoder.blocks.0.features.0.weight" in copied
    old_weight = original.condition.weight.detach()
    torch.testing.assert_close(
        extended.condition.weight[:, : old_weight.shape[1]], old_weight
    )
    assert extended.condition.weight[:, old_weight.shape[1] :].count_nonzero() == 0

    with pytest.raises(ValueError, match="dimensions"):
        replace(original.config, fold_latent=-1)


def test_doc3d_subset_plan_is_matched_bounded_and_rejects_archive_traversal():
    path = Path(__file__).resolve().parents[1] / "scripts/fetch_doc3d_subset.py"
    spec = importlib.util.spec_from_file_location("fetch_doc3d_subset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("img/1/first.png", b"example")
        archive.writestr("img/1/second.png", b"another")

    with zipfile.ZipFile(buffer) as archive:
        index = module.index_members(archive, "img")
        indexes = {kind: index for kind in module.KINDS}
        chosen, size = module.plan_members(indexes, 1, 37, 1024)
        assert len(chosen) == 1
        assert size == 28
        assert module.plan_members(indexes, 1, 37, 1024) == (chosen, size)

        with pytest.raises(ValueError, match="storage budget"):
            module.plan_members(indexes, 2, 37, 1)

    hostile = io.BytesIO()

    with zipfile.ZipFile(hostile, "w") as archive:
        archive.writestr("img/../escape.png", b"no")

    with zipfile.ZipFile(hostile) as archive:
        with pytest.raises(ValueError, match="archive member"):
            module.index_members(archive, "img")


class IdentityQuery(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(2))

    def forward(self, image, mask, queries):
        uv = queries + self.offset
        shape = torch.cat((uv, torch.zeros_like(uv[..., :1])), -1)
        return uv, shape


def partial_supervision():
    uv = material_queries((32, 32)).reshape(1, 32, 32, 2)
    support = torch.ones(1, 1, 32, 32, dtype=torch.bool)
    support[:, :, :, 16:] = False
    return {
        "image": torch.zeros(1, 3, 32, 32),
        "mask": torch.ones_like(support),
        "label_support": support,
        "material_uv": uv.permute(0, 3, 1, 2).clone(),
        "canonical_xyz": torch.cat((uv, torch.zeros_like(uv[..., :1])), -1),
        "canonical_xy": uv * 319,
    }


@pytest.mark.parametrize("loss_mode", ["standard", "jacobian"])
def test_unobserved_neighbor_labels_cannot_change_coordinate_loss(loss_mode):
    batch = partial_supervision()
    # The last origin is unobserved. Near the observed edge, right-hand taps
    # cross into unlabelled pixels even though the origin remains valid.
    queries = torch.tensor([[[14 / 31, 10 / 31], [15 / 31, 10 / 31], [24 / 31, 0.3]]])
    model = IdentityQuery()
    clean_loss, clean_metrics = forward_training_loss(
        model, batch, queries, device="cpu", loss_mode=loss_mode
    )
    assert float(clean_loss.detach()) < 1e-6
    assert all(value < 1e-6 for value in clean_metrics.values())

    with torch.no_grad():
        model.offset.copy_(torch.tensor([0.007, -0.003]))

    reference_loss, reference_metrics = forward_training_loss(
        model, batch, queries, device="cpu", loss_mode=loss_mode
    )
    reference_gradient = torch.autograd.grad(reference_loss, model.offset)[0]
    assert reference_loss > 0
    assert reference_gradient.abs().sum() > 0
    corrupted = dict(batch)
    corrupted["material_uv"] = torch.where(
        batch["label_support"],
        batch["material_uv"],
        torch.full_like(batch["material_uv"], 1000),
    )
    actual_loss, actual_metrics = forward_training_loss(
        model, corrupted, queries, device="cpu", loss_mode=loss_mode
    )
    actual_gradient = torch.autograd.grad(actual_loss, model.offset)[0]
    torch.testing.assert_close(actual_loss, reference_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_gradient, reference_gradient, rtol=0, atol=0)
    assert actual_metrics == reference_metrics


@pytest.mark.parametrize("loss_mode", ["standard", "jacobian"])
def test_absent_coordinate_support_has_zero_loss_and_finite_zero_gradient(loss_mode):
    batch = partial_supervision()
    batch["label_support"].zero_()
    batch["material_uv"].fill_(float("nan"))
    model = IdentityQuery()
    loss, metrics = forward_training_loss(
        model, batch, torch.tensor([[[0.2, 0.3]]]), device="cpu", loss_mode=loss_mode
    )
    loss.backward()
    assert float(loss.detach()) == 0
    assert all(value == 0 for value in metrics.values())
    torch.testing.assert_close(model.offset.grad, torch.zeros(2), rtol=0, atol=0)


def test_source_cycle_loss_is_invariant_to_source_frame_units():
    batch = partial_supervision()
    batch["photo_hw"] = torch.tensor([[320, 320]])
    model = IdentityQuery()

    with torch.no_grad():
        model.offset.copy_(torch.tensor([0.007, -0.003]))

    queries = torch.tensor([[[0.25, 0.35], [0.3, 0.4]]])
    reference, expected = forward_training_loss(
        model, batch, queries, device="cpu", loss_mode="jacobian"
    )
    expected_gradient = torch.autograd.grad(reference, model.offset)[0]
    changed = dict(batch)
    changed["canonical_xy"] = batch["canonical_xy"] * torch.tensor([2, 3])
    changed["photo_hw"] = torch.tensor([[960, 640]])
    result, actual = forward_training_loss(
        model, changed, queries, device="cpu", loss_mode="jacobian"
    )
    actual_gradient = torch.autograd.grad(result, model.offset)[0]
    torch.testing.assert_close(result, reference, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-5, atol=1e-7)
    assert actual["source_cycle"] == pytest.approx(expected["source_cycle"], abs=1e-8)


@pytest.mark.parametrize("source_hw", [[320], [[0, 320]], [[float("nan"), 320]]])
def test_source_cycle_rejects_invalid_source_frame_metadata(source_hw):
    batch = partial_supervision()
    batch["photo_hw"] = torch.tensor(source_hw)

    with pytest.raises(ValueError, match="Cycle supervision"):
        forward_training_loss(
            IdentityQuery(),
            batch,
            torch.tensor([[[0.2, 0.3]]]),
            device="cpu",
            loss_mode="jacobian",
        )
