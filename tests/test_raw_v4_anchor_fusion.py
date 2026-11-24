import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.anchor_fusion import fuse_anchored
from research.raw_v4_methods.intrinsic import render_field


def test_anchored_shape_reduces_mixed_shadow_without_whitening_warm_paper():
    y, x = np.mgrid[:180, :220].astype(np.float32)
    tone = np.float32([0.76, 0.62, 0.52])
    target = np.broadcast_to(tone, (*x.shape, 3)).copy()
    ink = (y % 19 < 2) & (x % 26 < 17)
    target[ink] *= 0.24

    depth = 0.27 * y / 180 + 0.36 * (x < 84)
    depth += 0.26 * np.exp(-(((x - 137 - 0.09 * y) / 4) ** 2))
    raw = linear_to_srgb(target * np.exp(-depth[..., None]))
    support = (x > 5) & (x < 214) & (y > 5) & (y < 174)
    prior = np.zeros_like(raw)

    fields = fuse_anchored(raw, support, prior)
    field = fields["anchored-spatial"]
    image = render_field(raw, support, field).corrected
    expected = linear_to_srgb(target)

    assert np.abs(image[support] - expected[support]).mean() < 0.045
    assert np.abs(image[ink & support] - expected[ink & support]).mean() < 0.04
    np.testing.assert_allclose(field, np.broadcast_to(field[..., :1], field.shape))
    np.testing.assert_array_equal(image[~support], raw[~support])
    assert image[support, 0].max() < 0.94


def test_anchored_stays_identity_on_flat_tinted_paper():
    raw = np.full((91, 103, 3), (0.82, 0.77, 0.67), np.float32)
    support = np.ones(raw.shape[:2], dtype=bool)
    fields = fuse_anchored(raw, support, np.zeros_like(raw))

    for field in fields.values():
        np.testing.assert_allclose(field, 0, atol=1e-6)
