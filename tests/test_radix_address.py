import dataclasses

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from oneshotscan.geometry.radix_address import (
    AddressConfig,
    SourceAddressModel,
    address_loss,
    decode_digits,
    encode_digits,
    interpolation_matrix,
    load_address_model,
    save_address_model,
)


def small_config(**overrides):
    return dataclasses.replace(
        AddressConfig(input_edge=64, grid_hw=(5, 7), channels=16, levels=4),
        **overrides,
    )


@pytest.mark.parametrize("levels", [1, 8, 12, 16])
def test_codec_covers_the_declared_range_with_a_half_bin_bound(levels):
    generator = torch.Generator().manual_seed(19)
    values = torch.rand((3, 5, 7, 2), generator=generator) * 1.25 - 0.125
    values[0, 0, 0] = torch.tensor([-0.125, 1.125])
    digits = encode_digits(values, levels)
    restored = decode_digits(digits)
    half_bin = 1.25 / (2 ** (levels + 1))

    assert digits.shape == (3, levels, 5, 7)
    assert (restored - values).abs().max() <= half_bin + 1e-7


@pytest.mark.parametrize(
    "values",
    [torch.tensor([[[-0.126, 0.5]]]), torch.tensor([[[float("nan"), 0.5]]])],
)
def test_codec_refuses_out_of_range_and_nonfinite_addresses(values):
    with pytest.raises(ValueError, match="coding range"):
        encode_digits(values, 8)


@pytest.mark.parametrize("value", [-1.0, 4.0, 0.5, float("nan")])
def test_decoder_refuses_invalid_digits(value):
    with pytest.raises(ValueError, match="integer"):
        decode_digits(torch.full((1, 3, 2, 2), value))


@pytest.mark.parametrize("channels", [24, 40, 8])
def test_config_checks_every_group_normalization_width(channels):
    with pytest.raises(ValueError, match="configuration"):
        small_config(channels=channels)


def test_interpolation_matrices_have_endpoint_aligned_bilinear_semantics():
    field = torch.arange(40, dtype=torch.float32).reshape(1, 2, 4, 5)
    actual = torch.einsum(
        "oh,bchw,pw->bcop",
        interpolation_matrix(4, 7),
        field,
        interpolation_matrix(5, 9),
    )
    expected = F.interpolate(field, (7, 9), mode="bilinear", align_corners=True)
    torch.testing.assert_close(actual, expected)


class ConditionalOracle(SourceAddressModel):
    def decision_logits(self, context, centers, widths, level):
        # The second decision changes which first-level prefix is preferable.
        logits = context.new_full((context.shape[0], 4, *context.shape[-2:]), -12)

        if level == 0:
            logits[:, 0] = np.log(0.55)
            logits[:, 1] = np.log(0.45)
        else:
            left = centers[:, 0] < 0.5
            logits[:] = 0
            logits[:, 3] = torch.where(left, 0.0, 8.0)

        return logits


def test_beam_decoding_keeps_joint_likelihood_and_selected_parent_prefix():
    beam = ConditionalOracle(small_config(levels=2, beam_width=4))
    greedy = ConditionalOracle(small_config(levels=2, beam_width=1))
    context = torch.zeros(1, 16, 2, 3)
    result = beam.decode_context(context)
    expected = decode_digits(torch.tensor([1, 3]).reshape(1, 2, 1, 1))
    torch.testing.assert_close(result, expected.expand_as(result))

    assert not torch.equal(result, greedy.decode_context(context))


@pytest.mark.parametrize("mode", ["radix", "coordinate"])
def test_loss_trains_rgb_features_and_replays_safe_checkpoint(tmp_path, mode):
    torch.manual_seed(31)
    model = SourceAddressModel(small_config(mode=mode))
    image = torch.rand(2, 3, 64, 64)
    target = torch.rand(2, 5, 7, 2) * 0.8 + 0.1
    loss, terms = address_loss(model, image, target, torch.zeros(2))
    loss.backward()

    assert torch.isfinite(loss)
    assert set(terms) == {"geometry", "absolute_log_aspect"}
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    model.eval()
    expected = model(image)
    path = tmp_path / "addresses.pt"
    save_address_model(model, path)
    restored = load_address_model(path)

    for before, after in zip(expected, restored(image)):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    assert expected[0].shape == target.shape


@pytest.mark.parametrize("mode", ["radix", "coordinate"])
def test_matched_controls_start_with_identical_rgb_features(mode):
    torch.manual_seed(47)
    model = SourceAddressModel(small_config(mode=mode))
    torch.manual_seed(47)
    reference = SourceAddressModel(small_config(mode="radix"))

    for name, tensor in reference.state_dict().items():
        if name.startswith(("encoder.", "global_context.", "context.", "aspect.")):
            torch.testing.assert_close(tensor, model.state_dict()[name], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
@pytest.mark.parametrize("mode", ["radix", "coordinate"])
def test_cuda_forward_and_backward_are_deterministic(mode):
    torch.use_deterministic_algorithms(True)

    try:
        torch.manual_seed(59)
        model = SourceAddressModel(small_config(mode=mode)).cuda()
        image = torch.rand(2, 3, 64, 64, device="cuda")
        target = torch.rand(2, 5, 7, 2, device="cuda")
        loss, _ = address_loss(model, image, target, torch.zeros(2, device="cuda"))
        loss.backward()
        first = model(image)[0]
        second = model(image)[0]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

        assert torch.isfinite(model.encoder[0].weight.grad).all()
    finally:
        torch.use_deterministic_algorithms(False)
