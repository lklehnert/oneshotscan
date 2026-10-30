import numpy as np
import pytest

from oneshotscan.geometry.periodic_coordinates import decode_periodic, encode_periodic


def test_exact_harmonics_recover_both_material_coordinates_and_endpoints():
    generator = np.random.default_rng(1181)
    points = np.vstack((generator.random((500, 2)), [[0, 0], [1, 1], [0, 1], [1, 0]]))
    decoded = decode_periodic(encode_periodic(points))
    np.testing.assert_allclose(decoded.material_uv, points, atol=1e-12)
    assert decoded.valid.all()
    assert decoded.circular_residual.max() < 1e-20


def test_small_phase_noise_is_measured_in_explicit_native_pixel_units():
    generator = np.random.default_rng(1187)
    points = generator.uniform(0.02, 0.98, (2000, 2))
    noisy = encode_periodic(points) + generator.normal(0, 0.005, (2000, 2, 4, 2))
    decoded = decode_periodic(noisy)
    error = np.linalg.norm((decoded.material_uv - points) * [1080, 1920], axis=-1)
    assert decoded.valid.all()
    assert np.quantile(error, 0.95) < 0.15


def test_missing_modulation_and_contradictory_harmonics_are_unsupported():
    points = np.array([[0.23, 0.67], [0.31, 0.81]])
    codes = encode_periodic(points)
    codes[0] = 0
    codes[1, :, 2] *= -1
    decoded = decode_periodic(codes, maximum_residual=0.1)
    assert not decoded.valid.any()


def test_consistently_wrong_codes_cannot_be_identified_by_decoder_residual():
    points = np.array([[0.15, 0.2]])
    wrong = points + [0.5, 0.5]
    decoded = decode_periodic(encode_periodic(wrong))
    assert decoded.valid.all()
    assert np.linalg.norm(decoded.material_uv - points) > 0.7


@pytest.mark.parametrize("frequencies", [(1, 2), (0.5, 1.7), (0.5, 2, 1), (0.5,)])
def test_invalid_frequency_systems_are_rejected(frequencies):
    with pytest.raises(ValueError):
        encode_periodic([[0.2, 0.3]], frequencies)


@pytest.mark.parametrize("points", [[[1.1, 0]], [[0, np.nan]], [[0, -0.1]]])
def test_invalid_material_targets_are_rejected(points):
    with pytest.raises(ValueError):
        encode_periodic(points)


def test_nonfinite_predicted_codes_are_rejected_explicitly():
    codes = encode_periodic([[0.2, 0.3]])
    codes[0, 0, 0, 0] = np.nan

    with pytest.raises(ValueError):
        decode_periodic(codes)
