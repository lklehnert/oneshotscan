import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.directional_crease import crease_detail


def test_narrow_valley_survives_tangential_filtering_on_gradient_and_step():
    y, x = np.mgrid[:196, :240].astype(np.float32)
    background = 0.78 * np.exp(-0.0018 * x - 0.32 * (x > 75))
    ridge = np.exp(-0.5 * ((x - 134) / 1.4) ** 2) * (y > 12) * (y < 170)
    photo = linear_to_srgb(
        np.repeat((background * np.exp(-0.52 * ridge))[..., None], 3, -1)
    )
    support = np.ones_like(x, dtype=bool)
    support[:, :4] = False

    field = crease_detail(photo, support)
    assert field[40:150, 134].mean() > 0.23
    assert field[:, 50:100].max() < 0.03
    assert field[180:, :].max() < 0.03
    assert not field[~support].any()


def test_flat_color_and_wide_ink_do_not_generate_crease_detail():
    x = np.mgrid[:180, :210][1]
    paper = np.where((x > 72) & (x < 105), 0.34, 0.71).astype(np.float32)
    photo = np.stack((paper, 0.9 * paper, 0.8 * paper), axis=-1)

    field = crease_detail(photo, np.ones_like(x, dtype=bool))
    assert field.max() < 0.03
