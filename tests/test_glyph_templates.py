from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from oneshotscan.geometry.glyph_templates import (
    build_glyph_bank,
    glyph_boxes,
    glyph_distances,
    ink_mask,
    masks_at_boxes,
    normalize_ink,
)


FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def glyph(character="R"):
    if not FONT.exists():
        pytest.skip("System font needed for deterministic template control")

    canvas = Image.new("L", (120, 120), color=0)
    ImageDraw.Draw(canvas).text(
        (15, 5), character, font=ImageFont.truetype(str(FONT), size=80), fill=255
    )
    return (np.asarray(canvas) > 127).astype(np.uint8)


def test_template_has_zero_self_distance_and_preserves_anisotropy():
    reference = glyph()
    bank = build_glyph_bank([FONT], characters="R")
    stretched = cv2.resize(reference, (180, 120), interpolation=cv2.INTER_NEAREST)
    result = glyph_distances([reference, stretched], bank)
    assert result["scores"][0] < 0.015
    assert result["scores"][1] > result["scores"][0] + 0.01
    assert result["labels"] == ["DejaVuSans.ttf:R"] * 2
    assert len(next(iter(bank.font_hashes.values()))) == 64


def test_isotropic_normalization_ignores_empty_padding():
    mask = np.zeros((14, 20), dtype=np.uint8)
    mask[3:10, 5:9] = 1
    assert np.array_equal(normalize_ink(mask), normalize_ink(mask[3:10, 5:9]))


def test_missing_glyph_keeps_a_penalty():
    bank = build_glyph_bank([FONT], characters="R")
    result = glyph_distances([np.zeros((10, 10), dtype=np.uint8)], bank)
    assert result["scores"].tolist() == [1.0]
    assert result["missing"].tolist() == [True]


def test_no_components_are_explicit():
    image = np.ones((100, 120, 3), dtype=np.float32)
    assert glyph_boxes(image).shape == (0, 4)
    assert ink_mask(image).sum() == 0
    masks = masks_at_boxes(image, np.array([[20, 20, 10, 15]]))
    assert len(masks) == 1
    assert masks[0].sum() == 0


def test_component_detection_and_fixed_support():
    image = np.ones((100, 120), dtype=np.float32)
    image[20:40, 30:36] = 0
    image[38:42, 30:44] = 0
    boxes = glyph_boxes(image)
    assert len(boxes) == 1
    assert masks_at_boxes(image, boxes)[0].sum() > 0


@pytest.mark.parametrize(
    "image",
    [np.zeros((2,)), np.full((4, 4), np.nan), np.full((4, 4), 1.1)],
)
def test_invalid_images(image):
    with pytest.raises(ValueError):
        ink_mask(image)


@pytest.mark.parametrize("boxes", [[[0, 0, 0, 4]], [[-1, 0, 2, 4]], [[99, 0, 4, 4]]])
def test_invalid_support(boxes):
    with pytest.raises(ValueError):
        masks_at_boxes(np.ones((100, 100)), boxes)


def test_invalid_font_bank():
    with pytest.raises(ValueError):
        build_glyph_bank([])

    with pytest.raises(ValueError):
        build_glyph_bank([FONT], characters="RR")
