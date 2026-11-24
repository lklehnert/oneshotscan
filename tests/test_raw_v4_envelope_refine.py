import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.envelope_refine import refine_envelope
from research.raw_v4_methods.intrinsic import render_field


def test_refinement_does_not_lift_clean_print_without_a_shadow_prior():
    support = np.ones((96, 120), dtype=bool)
    support[:, :12] = False
    raw = np.full((*support.shape, 3), 0.71, np.float32)
    raw[30:58, 35:69] = (0.35, 0.25, 0.23)
    raw[68:77, 26:85] = 0.45
    raw[~support] = 0.1
    prior = np.zeros_like(raw)

    fields = refine_envelope(raw, support, prior)
    for name in ("envelope", "detail"):
        np.testing.assert_array_equal(fields[name], prior)

    assert fields["white-paper"][support].min() > 0
    np.testing.assert_array_equal(fields["white-paper"][~support], 0)


def test_refinement_reduces_undercorrection_on_fold_plus_gradient():
    support = np.ones((135, 150), dtype=bool)
    u = np.linspace(0, 1, support.shape[1], dtype=np.float32)
    v = np.linspace(0, 1, support.shape[0], dtype=np.float32)
    truth = 0.20 * v[:, None] + 0.63 * (u[None, :] > 0.53)
    truth = np.repeat(np.float32(truth)[..., None], 3, axis=-1)
    material = np.full_like(truth, 0.56)
    material[44:48, 20:110] = (0.10, 0.15, 0.05)
    raw = linear_to_srgb(material * np.exp(-truth))
    target = linear_to_srgb(material)
    prior = np.float32(0.62 * truth)
    fields = refine_envelope(raw, support, prior)

    before = np.abs(render_field(raw, support, prior).corrected - target).mean()
    for name in ("envelope", "detail"):
        after = np.abs(
            render_field(raw, support, fields[name]).corrected - target
        ).mean()
        assert after < 0.65 * before

    # A shadow correction is shared with narrow print, not an inpainted stripe.
    np.testing.assert_allclose(
        fields["detail"][46, 85], fields["detail"][49, 85], atol=0.05
    )
