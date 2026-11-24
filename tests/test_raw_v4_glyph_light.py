import cv2
import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb
from research.raw_v4_methods.glyph_light import refine_glyphs


def _text_page():
    labels = np.zeros((360, 480), np.uint8)
    for x in range(20, 450, 28):
        for y in range(24, 344, 28):
            cv2.putText(labels, "E", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1, 2)

    ink = labels.astype(bool)
    page = np.broadcast_to(np.where(ink, 0.12, 0.72)[..., None], (*ink.shape, 3))
    support = np.ones_like(ink)
    prior = np.zeros(page.shape, np.float32)
    prior[:, 240:] = 0.28
    return page.astype(np.float32), ink, support, prior


def test_glyph_concordance_improves_underestimated_attenuation():
    page, _, support, prior = _text_page()
    truth = np.zeros_like(prior)
    truth[:, 240:] = 0.68
    observed = linear_to_srgb(page * np.exp(-truth))

    field, matches = refine_glyphs(observed, support, prior)

    assert matches >= 30
    np.testing.assert_array_equal(field[:, :240], prior[:, :240])
    assert np.abs(field - truth).mean() < 0.8 * np.abs(prior - truth).mean()


def test_darker_paper_with_same_ink_does_not_supply_light_evidence():
    page, ink, support, prior = _text_page()
    darker_material = ~ink[:, 240:]
    page[:, 240:][darker_material] *= np.exp(-0.65)

    field, matches = refine_glyphs(linear_to_srgb(page), support, prior)

    assert matches == 0
    np.testing.assert_array_equal(field, prior)
