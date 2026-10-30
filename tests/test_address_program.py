import numpy as np
import pytest

from oneshotscan.geometry.address_program import AddressProgramCodec


def test_native_source_addresses_roundtrip_with_the_exact_quantization_bound():
    codec = AddressProgramCodec((17, 13))
    source_hw = (1536, 1579)
    rng = np.random.default_rng(349)
    extent = np.asarray(source_hw[::-1]) - 1
    xy = rng.uniform(0, 1, (*codec.material_hw, 2)) * extent
    tokens = codec.encode(xy, 0.713, source_hw)
    decoded = codec.decode(tokens, source_hw)
    errors = np.linalg.norm(decoded.xy - xy, axis=-1)
    assert errors.max() <= codec.maximum_quantization_error(source_hw) + 1e-10
    assert abs(np.log(decoded.width_over_height / 0.713)) <= np.log(100) / (2 * 65535)
    assert len(tokens) == 12 + 4 * 17 * 13


def test_all_four_page_corners_have_exact_source_endpoint_addresses():
    codec = AddressProgramCodec((2, 2))
    xy = np.array([[[0, 0], [1578, 0]], [[0, 1535], [1578, 1535]]], dtype=float)
    tokens = codec.encode(xy, 1, (1536, 1579))
    decoded = codec.decode(tokens, (1536, 1579))
    np.testing.assert_array_equal(decoded.xy, xy)
    assert tokens[11:-1].tolist() == [
        0,
        0,
        0,
        0,
        255,
        255,
        0,
        0,
        0,
        0,
        255,
        255,
        255,
        255,
        255,
        255,
    ]


def test_grammar_syntax_depends_only_on_configured_sampling_resolution():
    first = AddressProgramCodec((9, 7))
    second = AddressProgramCodec((9, 7))
    np.testing.assert_array_equal(first.forced_tokens(), second.forced_tokens())
    assert np.sum(first.forced_tokens() < 0) == 2 + 4 * 9 * 7


@pytest.mark.parametrize("ratio", [0.1, 10.0])
def test_aspect_range_endpoints_are_represented(ratio):
    codec = AddressProgramCodec((2, 2))
    tokens = codec.encode(np.zeros((2, 2, 2)), ratio, (100, 100))
    decoded = codec.decode(tokens, (100, 100))
    assert decoded.width_over_height == pytest.approx(ratio)


@pytest.mark.parametrize("mutation", ["truncated", "instruction", "byte", "type"])
def test_malformed_programs_are_rejected_without_repair(mutation):
    codec = AddressProgramCodec((2, 2))
    tokens = codec.encode(np.zeros((2, 2, 2)), 1, (100, 100))

    if mutation == "truncated":
        tokens = tokens[:-1]
    elif mutation == "instruction":
        tokens[4] = codec.WIDTH
    elif mutation == "byte":
        tokens[11] = codec.END
    else:
        tokens = tokens.astype(float)

    with pytest.raises(ValueError):
        codec.decode(tokens, (100, 100))


def test_unsupported_annotation_addresses_are_not_clamped():
    codec = AddressProgramCodec((2, 2))
    xy = np.zeros((2, 2, 2))
    xy[0, 0, 0] = -0.01

    with pytest.raises(ValueError):
        codec.encode(xy, 1, (100, 100))


@pytest.mark.parametrize("grid_hw", [(1, 2), (True, 7), (3.5, 4)])
def test_invalid_sampling_lattice_is_rejected(grid_hw):
    with pytest.raises(ValueError):
        AddressProgramCodec(grid_hw)
