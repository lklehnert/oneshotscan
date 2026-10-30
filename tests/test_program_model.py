import numpy as np
import pytest
import torch

from oneshotscan.geometry.program_model import AddressProgramModel, program_loss


@pytest.fixture(autouse=True)
def single_threaded_torch():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def small_model():
    return AddressProgramModel(
        (3, 3), dimension=32, heads=4, decoder_layers=2, image_grid=4, image_side=64
    )


def test_future_target_tokens_cannot_change_earlier_logits():
    torch.manual_seed(83)
    model = small_model().eval()
    image = torch.rand(2, 3, 64, 64)
    prefix = torch.randint(0, 256, (2, 12))
    changed = prefix.clone()
    changed[:, 7:] = torch.randint(0, 256, changed[:, 7:].shape)
    first = model(image, prefix)
    second = model(image, changed)
    torch.testing.assert_close(first[:, :7], second[:, :7], atol=1e-6, rtol=1e-6)


def test_cached_decoding_matches_complete_causal_prefix_evaluation():
    torch.manual_seed(89)
    model = small_model().eval()
    image = torch.rand(2, 3, 64, 64)
    prefix = torch.randint(0, 256, (2, 11))

    with torch.no_grad():
        memory = model.encode_image(image)
        expected = model.forward_tokens(memory, prefix)
        caches = model.make_cache(memory)
        actual = torch.cat(
            [
                model.decode_step(prefix[:, index : index + 1], index, caches)
                for index in range(prefix.shape[1])
            ],
            dim=1,
        )

    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


def test_generation_uses_only_rgb_and_image_independent_syntax():
    model = small_model().eval()
    generated = model.generate(torch.rand(2, 3, 64, 64)).numpy()
    forced = model.codec.forced_tokens()
    np.testing.assert_array_equal(
        generated[:, forced >= 0], np.tile(forced[forced >= 0], (2, 1))
    )
    assert (generated[:, forced < 0] <= 255).all()

    for tokens in generated:
        decoded = model.codec.decode(tokens, (1536, 1579))
        assert decoded.xy.shape == (3, 3, 2)


def test_configuration_and_weights_roundtrip_without_a_prefix_cache():
    model = small_model().eval()
    restored = AddressProgramModel(**model.configuration).eval()
    restored.load_state_dict(model.state_dict())
    image = torch.rand(1, 3, 64, 64)
    torch.testing.assert_close(model.generate(image), restored.generate(image))


def test_discrete_program_loss_backpropagates_into_rgb_features():
    model = small_model()
    image = torch.rand(2, 3, 64, 64)
    tokens = torch.randint(0, 256, (2, 10))
    logits = model(image, tokens)
    loss, terms = program_loss(
        logits, tokens, torch.ones(10, dtype=torch.bool), ordinal_weight=0.1
    )
    loss.backward()
    gradient = model.image_features[0].weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert set(terms) == {"cross_entropy", "ordinal_cost"}


@pytest.mark.parametrize(
    "options", [{"dimension": 30}, {"heads": 3}, {"decoder_layers": 0}]
)
def test_invalid_model_options_are_rejected(options):
    with pytest.raises(ValueError):
        AddressProgramModel((3, 3), **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_forward_backward_and_cached_generation_are_finite():
    model = small_model().cuda()
    image = torch.rand(2, 3, 64, 64, device="cuda")
    tokens = torch.randint(0, 256, (2, 10), device="cuda")
    logits = model(image, tokens)
    loss, _ = program_loss(
        logits, tokens, torch.ones(10, dtype=torch.bool, device="cuda")
    )
    loss.backward()
    assert torch.isfinite(model.image_features[0].weight.grad).all()
    generated = model.eval().generate(image)
    assert generated.is_cuda
