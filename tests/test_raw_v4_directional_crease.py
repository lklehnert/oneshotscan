import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.directional_crease import (
    _strip_vote,
    compare_crease_detail,
    crease_detail,
)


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

    shape, checked = compare_crease_detail(photo, support)
    np.testing.assert_array_equal(shape, field)
    np.testing.assert_array_equal(checked, field)


def test_flat_color_and_wide_ink_do_not_generate_crease_detail():
    x = np.mgrid[:180, :210][1]
    paper = np.where((x > 72) & (x < 105), 0.34, 0.71).astype(np.float32)
    photo = np.stack((paper, 0.9 * paper, 0.8 * paper), axis=-1)

    field = crease_detail(photo, np.ones_like(x, dtype=bool))
    assert field.max() < 0.03


def test_two_tone_vote_distinguishes_multiplication_from_covering_ink():
    flank = np.tile(np.float32([-1.35, -0.25, -0.25]), 11)[None]
    opposite = flank - 0.12
    mid = (flank + opposite) / 2
    shaded = mid - 0.45
    covered = np.minimum(mid, -0.76)

    depth, support, reject = _strip_vote(flank, shaded, opposite)
    np.testing.assert_allclose(depth, [0.45], atol=1e-6)
    np.testing.assert_array_equal(support, [1])
    np.testing.assert_array_equal(reject, [0])

    _, support, reject = _strip_vote(flank, covered, opposite)
    np.testing.assert_array_equal(support, [0])
    np.testing.assert_array_equal(reject, [1])


def test_scan_strips_verify_local_crease_when_print_and_paper_agree():
    y, x = np.mgrid[:196, :240].astype(np.float32)
    ink = np.where(y % 9 < 4, 0.31, 1).astype(np.float32)
    tone = 0.78 * ink * np.exp(-0.0018 * x - 0.32 * (x > 75))
    ridge = np.exp(-0.5 * ((x - 134) / 1.4) ** 2) * (y > 12) * (y < 170)
    photo = linear_to_srgb(np.repeat((tone * np.exp(-0.52 * ridge))[..., None], 3, -1))
    support = np.ones_like(x, dtype=bool)
    support[:, :4] = False

    shape, checked = compare_crease_detail(photo, support)
    assert (checked - shape)[45:140, 134].mean() > 0.035
    assert not checked[~support].any()
