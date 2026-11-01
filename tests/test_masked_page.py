"""Reconstruction support, independent chart decoding and safe encoder transfer."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

from oneshotscan.geometry.masked_page import (
    MaskedPageConfig,
    MaskedPageGeometry,
    MaskedPagePretrainer,
    geometry_checkpoint,
    load_masked_page_geometry,
    patchify,
    transfer_photographic_encoder,
    unpatchify,
)
from oneshotscan.pipeline.masked_page_scanner import MaskedPageScanner


def small_config():
    return MaskedPageConfig(
        input_edge=64,
        patch_edge=8,
        width=32,
        encoder_depth=2,
        heads=4,
        chart_depth=2,
        reconstruction_width=32,
        reconstruction_depth=1,
        grid_rows=13,
        grid_cols=9,
    )


def test_patch_layout_roundtrips_every_source_value():
    pixels = torch.arange(2 * 3 * 64 * 64).reshape(2, 3, 64, 64).float()
    patches = patchify(pixels, 8)
    restored = unpatchify(patches, 8, (64, 64))
    torch.testing.assert_close(pixels, restored, atol=0, rtol=0)


@pytest.mark.parametrize("ratio", [0, 1, -0.1, 1.1])
def test_masking_requires_visible_and_hidden_patches(ratio):
    model = MaskedPagePretrainer(small_config())

    with pytest.raises(ValueError, match="visible and hidden"):
        model(torch.rand(1, 3, 64, 64), mask_ratio=ratio)


def test_mask_schedule_is_seeded_and_exactly_selects_hidden_patches():
    model = MaskedPagePretrainer(small_config())
    pixels = torch.rand(2, 3, 64, 64)
    prediction, mask = model(pixels, generator=torch.Generator().manual_seed(29))
    second, repeated_mask = model(pixels, generator=torch.Generator().manual_seed(29))
    torch.testing.assert_close(mask, repeated_mask, atol=0, rtol=0)
    torch.testing.assert_close(prediction, second, atol=0, rtol=0)
    assert mask.sum().item() == 96


def test_only_masked_patches_contribute_to_reconstruction_loss():
    model = MaskedPagePretrainer(small_config())
    pixels = torch.rand(1, 3, 64, 64)
    prediction, mask = model(pixels, generator=torch.Generator().manual_seed(11))
    first = model.loss(pixels, prediction, mask)
    changed_visible = prediction + (1 - mask)[..., None] * 100
    second = model.loss(pixels, changed_visible, mask)
    torch.testing.assert_close(first, second, atol=0, rtol=0)

    first.backward()
    gradients = model.encoder.patch_embedding.weight.grad
    assert gradients is not None
    assert torch.isfinite(gradients).all()
    assert gradients.abs().sum() > 0


def test_geometry_prediction_has_no_rgb_and_spans_all_four_edges():
    model = MaskedPageGeometry(small_config())
    grid, aspect = model(torch.rand(2, 3, 64, 64))
    assert grid.shape == (2, 2, 13, 9)
    assert aspect.shape == (2,)
    torch.testing.assert_close(grid, model.reference_chart.expand_as(grid))
    torch.testing.assert_close(aspect, torch.zeros_like(aspect))
    assert not hasattr(model, "pixel_head")
    assert not hasattr(model, "coarse")


def test_geometry_gradients_reach_photographic_tokens():
    model = MaskedPageGeometry(small_config())
    torch.nn.init.normal_(model.coordinate_head.weight, std=0.01)
    pixels = torch.rand(2, 3, 64, 64, requires_grad=True)
    grid, aspect = model(pixels)
    (grid.square().mean() + aspect.square().mean()).backward()
    assert torch.isfinite(pixels.grad).all()
    assert pixels.grad.abs().sum() > 0
    assert model.encoder.blocks[0].attention.query.weight.grad.abs().sum() > 0


def test_encoder_transfer_preserves_identical_material_decoder(tmp_path):
    config = small_config()
    pretrained = MaskedPagePretrainer(config)
    checkpoint = tmp_path / "encoder.pt"
    torch.save(
        {
            "schema": "oneshotscan-masked-page-pretraining-v1",
            "configuration": asdict(config),
            "encoder_state_dict": pretrained.encoder.state_dict(),
            "identity": {"training_split_only": True},
        },
        checkpoint,
    )
    model = MaskedPageGeometry(config)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    identity = transfer_photographic_encoder(model, checkpoint)
    assert identity == {"training_split_only": True}

    for name, value in model.state_dict().items():
        if name.startswith("encoder."):
            torch.testing.assert_close(
                value, pretrained.encoder.state_dict()[name.removeprefix("encoder.")]
            )
        else:
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)


def test_checkpoint_replay_and_rgb_only_scanner_contract(tmp_path):
    model = MaskedPageGeometry(small_config()).eval()
    checkpoint = tmp_path / "geometry.pt"
    torch.save(geometry_checkpoint(model, {"arm": "fresh-control"}), checkpoint)
    loaded, identity = load_masked_page_geometry(checkpoint)
    pixels = torch.rand(1, 3, 64, 64)

    for first, second in zip(model(pixels), loaded(pixels)):
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    assert identity == {"arm": "fresh-control"}
    scanner = MaskedPageScanner(checkpoint, maximum_output_edge=128)
    photo = np.full((120, 160, 3), 0.5, dtype=np.float32)
    result = scanner.scan(photo)
    diagnostics = result["diagnostics"]
    assert diagnostics["timing_ms"]["geometry_total"] > 0
    assert not diagnostics["method"]["learned_rgb_output"]
    assert not diagnostics["method"][
        "pretraining_reconstruction_decoder_used_at_inference"
    ]


def test_incompatible_encoder_or_geometry_checkpoint_is_rejected(tmp_path):
    checkpoint = tmp_path / "wrong.pt"
    torch.save({"schema": "unknown"}, checkpoint)

    with pytest.raises(ValueError, match="Unsupported"):
        load_masked_page_geometry(checkpoint)

    with pytest.raises(ValueError, match="pretraining checkpoint"):
        transfer_photographic_encoder(MaskedPageGeometry(small_config()), checkpoint)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_pretraining_and_supervision_have_finite_deterministic_gradients():
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = MaskedPagePretrainer(small_config()).cuda()
        pixels = torch.rand(2, 3, 64, 64, device="cuda")
        predicted, mask = model(pixels, generator=torch.Generator().manual_seed(7))
        loss = model.loss(pixels, predicted, mask)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
    finally:
        torch.use_deterministic_algorithms(previous)


def test_geometry_trace_replays_both_output_contracts():
    torch.manual_seed(83)
    model = MaskedPageGeometry(small_config()).eval()
    torch.nn.init.normal_(model.coordinate_head.weight, std=0.002)
    pixels = torch.rand(1, 3, 64, 64)

    with torch.no_grad():
        expected = model(pixels)
        traced = torch.jit.trace(model, pixels)(pixels)

    for first, second in zip(expected, traced, strict=True):
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)


def test_scanner_replays_the_original_photograph_without_generated_pixels(tmp_path):
    from oneshotscan.geometry.resample import resample_bilinear_tiled

    model = MaskedPageGeometry(small_config()).eval()
    checkpoint = tmp_path / "geometry.pt"
    torch.save(geometry_checkpoint(model, {"arm": "fresh-control"}), checkpoint)
    scanner = MaskedPageScanner(checkpoint, maximum_output_edge=128)
    rng = np.random.default_rng(17)
    photograph = rng.random((120, 160, 3), dtype=np.float32)
    result = scanner.scan(photograph)
    restoration = result["restoration"]
    replay = resample_bilinear_tiled(photograph, restoration.backward)
    np.testing.assert_array_equal(replay.image, restoration.result.image)
    np.testing.assert_array_equal(replay.valid, restoration.result.valid)
