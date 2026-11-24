import numpy as np

from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_followup.light import lighting_variants, projected_paper
from research.raw_v4_methods.chroma import chroma_fields
from research.raw_v4_methods.inference import apply_log_gain
from research.raw_v4_methods.regional import (
    COMPARISON_ARMS,
    paper_weights,
    regional_variants,
)
from research.raw_v4_methods.relative import relative_fields, relative_variants
from scripts.evaluate_raw_v4_regional import _fit, score
from scripts.scan_raw_v4_pipeline import EXPERIMENTAL_METHOD, bounded_scan, light_scan


def test_paper_selector_distinguishes_light_neutral_paper_from_dark_or_color():
    image = np.full((120, 150, 3), 0.63, dtype=np.float32)
    image[40:85, 10:40] = 0.21
    image[40:85, 100:140] = (0.63, 0.26, 0.22)
    flags = np.ones(image.shape[:2], dtype=bool)
    flags[0] = False
    seeds = flags.copy()
    seeds[40:85, 40:90] = False

    tone, supported = paper_weights(image, np.full_like(image, 2.4), seeds, flags)

    assert tone[60, 6] > 0.8
    assert tone[60, 20] == tone[60, 110] == 0
    assert np.all(tone[0] == 0)
    assert np.all(supported <= tone)
    assert supported[60, 65] == 0 < tone[60, 65]


def test_arm_safety_and_unchanged_shortlist():
    image = np.full((100, 160, 3), 0.63, dtype=np.float32)
    image[:, 50:] = (0.8, 0.77, 0.75)
    image[40:58, 52:64] = (0.31, 0.3, 0.29)
    image[30, 20] = (1.0, 0.2, 0.3)
    valid = np.ones(image.shape[:2], dtype=bool)
    valid[:2] = False
    paper = valid.copy()
    paper[:, -10:] = False
    support = valid & paper
    original = image.copy()

    arms, _ = regional_variants(image, valid, paper)

    assert tuple(arms) == COMPARISON_ARMS
    np.testing.assert_array_equal(image, original)
    baseline = lighting_variants(image, valid, paper)
    np.testing.assert_array_equal(arms["raw"], image)
    np.testing.assert_array_equal(arms["classical"], baseline["classical"].image)
    base = baseline["neutral-smoothed"]
    chroma = chroma_fields(image, base.gain, base.paper_seed)["chroma-global"]
    np.testing.assert_array_equal(
        arms["chroma-global"], apply_log_gain(image, support, chroma)
    )

    for name, result in arms.items():
        np.testing.assert_array_equal(result[~support], image[~support])
        if name == "classical":
            continue

        assert np.all(result >= image - 1e-7)
        assert not np.any(
            (np.rint(result.max(axis=-1) * 255) == 255)
            & (image.max(axis=-1) < 254.5 / 255)
        )

    assert not np.array_equal(arms["regional-support"], image)
    assert not np.array_equal(arms["regional-tone"], arms["bounded-classical"])


def test_no_paper_evidence_is_exact_identity():
    valid = np.ones((45, 60), dtype=bool)
    for image, flags in (
        (np.zeros((45, 60, 3), dtype=np.float32), valid),
        (np.full((45, 60, 3), 0.6, dtype=np.float32), ~valid),
    ):
        arms, weights = regional_variants(image, flags)

        for result in arms.values():
            np.testing.assert_array_equal(result, image)

        assert not any(np.any(a) for a in weights.values())


def test_external_scoring_uses_shadow_partitions_without_upsampling():
    image = np.zeros((4, 6, 3), dtype=np.float32)
    reference = image.copy()
    reference[:, :3] = 0.5
    mask = reference[..., 0] > 0
    valid = np.ones(mask.shape, bool)

    scores = score(image, image, reference, valid, mask)

    assert scores["rgb_mae"] == 0.25
    assert scores["shadow_mae"] == 0.5 and scores["nonshadow_mae"] == 0
    assert scores["changed_8bit"] == 0
    assert score(image, image, reference, valid, ~valid)["shadow_mae"] is None
    assert _fit(reference) is reference
    assert _fit(mask.astype(np.float32), 3, mask=True).shape == (2, 3)


def test_relative_fields_match_bright_plateau_and_ablate_chroma_and_gate():
    bright = np.float32([0.72, 0.58, 0.48])
    observed = np.tile(bright, (10, 30, 1))
    observed[:, :10] = bright / np.float32([2.0, 2.4, 3.0])
    observed[:, 10:20] = bright / 1.10
    seeds = np.ones(observed.shape[:2], dtype=bool)
    confidence = np.float32(seeds)
    confidence[:, 0] = 0

    fields = relative_fields(observed, seeds, confidence)
    restored = observed * np.exp(fields["relative-rgb-gated"])

    np.testing.assert_allclose(restored[3, 4], bright, rtol=1e-6)
    np.testing.assert_array_equal(restored[:, 10:], observed[:, 10:])
    assert np.all(fields["relative-rgb"][:, 10:20] > 0)
    assert np.all(
        fields["relative-neutral-gated"][3, 4]
        == fields["relative-neutral-gated"][3, 4, 0]
    )
    assert all(np.all(field[:, 0] == 0) for field in fields.values())


def test_lighting_cli_arm_preserves_clean_tinted_page_and_live_support():
    raw = np.full((80, 120, 3), (0.78, 0.71, 0.60), dtype=np.float32)
    raw[30:36, 24:42] *= 0.4
    valid = np.ones(raw.shape[:2], dtype=bool)
    for output in relative_variants(raw, valid).values():
        np.testing.assert_array_equal(output, raw)

    raw[:, :45] *= 0.66
    xy = np.array([[[0, 0], [119, 0]], [[0, 79], [119, 79]]], np.float32)
    source_mask = np.full(valid.shape, 255, dtype=np.uint8)
    source_mask[0:4] = 0
    corrected, support = light_scan(
        {"image": raw, "valid": valid, "xy": xy}, source_mask, EXPERIMENTAL_METHOD
    )

    assert np.all(corrected[15, 10] > raw[15, 10])
    np.testing.assert_array_equal(corrected[~support], raw[~support])
    original_clipping = np.rint(raw.max(axis=-1) * 255) == 255
    assert not np.any(
        (np.rint(corrected.max(axis=-1) * 255) == 255) & ~original_clipping
    )


def test_bounded_scan_exports_the_benchmarked_multiplicative_correction():
    h, w = 90, 110
    raw = np.full((h, w, 3), 0.78, np.float32)
    raw[:, :49] *= 0.66
    raw[30:38, 18:53] *= 0.5
    valid = np.ones((h, w), bool)
    valid[-3:] = False
    xy = np.float32([[[0, 0], [w - 1, 0]], [[0, h - 1], [w - 1, h - 1]]])
    source_mask = np.full((h, w), 255, np.uint8)
    source_mask[:, :5] = 0

    field, support = bounded_scan({"image": raw, "valid": valid, "xy": xy}, source_mask)
    predicted = projected_paper(source_mask, xy, (h, w))
    baselines, _ = regional_variants(raw, valid, predicted)

    assert support.any() and (~support).any()
    np.testing.assert_array_equal(support, predicted & valid)
    np.testing.assert_array_equal(field.corrected[~support], raw[~support])
    np.testing.assert_allclose(
        field.corrected, baselines["bounded-classical"], atol=2e-7
    )
    np.testing.assert_allclose(
        srgb_to_linear(field.corrected),
        srgb_to_linear(raw) * field.applied_gain,
        atol=4e-7,
    )
    assert np.max(field.requested_log_gain) <= np.log(4) + 1e-6
    assert np.max(field.applied_gain) > 1
