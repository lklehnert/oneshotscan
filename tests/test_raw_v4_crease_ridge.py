import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.crease_ridge import ridge_residual


def test_ridge_requires_a_bright_shoulder_not_only_a_dark_band():
    h, w = 240, 300
    support = np.ones((h, w), dtype=bool)
    x = np.arange(w) - w / 2
    trough = 0.50 * np.exp(-0.5 * (x / 3.0) ** 2)
    shoulder = 0.30 * np.exp(-0.5 * ((x - 6.0) / 1.8) ** 2)

    def render(log_light):
        linear = np.broadcast_to(0.55 * np.exp(log_light[None, :, None]), (h, w, 3))
        return linear_to_srgb(np.float32(linear))

    just_dark = ridge_residual(render(-trough), support)
    paired = ridge_residual(render(shoulder - trough), support)
    assert just_dark.max() < 0.02
    assert paired[30:-30, w // 2].mean() > 0.16
    assert paired[:, : w // 2 - 18].max() == 0
    assert not paired[~support].any()
