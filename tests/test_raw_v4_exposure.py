import numpy as np
import pytest

from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.exposure_gauge import descriptor, fit_gauge, shift_exposure
from scripts.evaluate_raw_v4_exposure import desired_shift


def test_signed_scalar_preserves_linear_color_and_unsupported_pixels():
    image = np.float32([[[0.24, 0.55, 0.79], [1, 0.42, 0.63], [0.51, 0.70, 0.90]]])
    support = np.array([[True, True, False]])

    darkened = shift_exposure(image, support, -0.35)
    np.testing.assert_allclose(
        srgb_to_linear(darkened[support]),
        srgb_to_linear(image[support]) * np.exp(-0.35),
        atol=2e-7,
    )
    np.testing.assert_array_equal(darkened[~support], image[~support])

    brightened = shift_exposure(image, support, 0.9)
    assert brightened[0, 0].max() <= 254.5 / 255
    np.testing.assert_array_equal(brightened[0, 1:], image[0, 1:])
    assert shift_exposure(image, support, 0) is image
    with pytest.raises(ValueError, match="finite"):
        shift_exposure(image, support, np.nan)


def test_fit_can_predict_opposite_shifts_but_identity_when_gate_is_zero():
    samples = np.linspace(-1, 1, 41)[:, None]
    gates = np.ones(len(samples))
    labels = -0.28 * samples[:, 0]
    gauges = fit_gauge(samples, gates, labels, gates, ridge=0.015)

    np.testing.assert_allclose(gauges.predict(samples, gates), labels, atol=0.005)
    np.testing.assert_array_equal(gauges.predict(samples, gates * 0), gates * 0)


def test_descriptor_and_reference_label_keep_flat_prior_at_identity():
    image = np.full((24, 32, 3), 0.66, dtype=np.float32)
    support = np.ones(image.shape[:2], dtype=bool)
    features, gate = descriptor(image, image, np.zeros_like(image), support)
    assert features.shape == (10,)
    assert gate == 0

    shifted = shift_exposure(image, support, -0.46)
    assert desired_shift(image, shifted) == pytest.approx(-0.46, abs=2e-6)
