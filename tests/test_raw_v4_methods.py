"""Check scannable coordinate and gain contracts without CUDA or trained assets."""

import numpy as np
import pytest

from oneshotscan.pipeline.raw_scan import check_grid
from research.raw_v4_followup.interior import lattice
from research.raw_v4_methods.synthetic import (
    GRID_HW,
    PROFILES,
    illuminate,
    procedural_page,
    render_correction,
    residual,
    synthesize_geometry,
)


@pytest.mark.parametrize("profile", PROFILES)
def test_synthetic_maps_are_safe_and_have_invertible_rasterization(profile):
    rng = np.random.default_rng(246)
    target = np.broadcast_to(lattice((96, 73))[..., :1], (96, 73, 3)).astype(np.float32)
    delta = residual(rng, profile)
    correction = lattice(GRID_HW) + delta
    np.testing.assert_array_equal(delta[[0, -1]], 0)
    np.testing.assert_array_equal(delta[:, [0, -1]], 0)
    assert check_grid(correction)["minimum_cell_jacobian"] > 0

    warped = synthesize_geometry(target, delta)
    restored = render_correction(warped, delta)
    np.testing.assert_allclose(restored, target, atol=0.0021)


def test_synthetic_page_and_light_are_seeded_and_clean_is_exact():
    a = procedural_page(np.random.default_rng(51))
    b = procedural_page(np.random.default_rng(51))
    np.testing.assert_array_equal(a, b)

    image, field = illuminate(np.random.default_rng(42), b, "clean")
    np.testing.assert_array_equal(image, b)
    np.testing.assert_array_equal(field, 0)


def test_composition_preserves_border_and_exact_identity():
    pytest.importorskip("torch")
    from research.raw_v4_methods.inference import compose

    anchor = lattice((23, 17)) * [120, 160] + [8, 9]
    field = np.zeros((*GRID_HW, 2), dtype=np.float32)
    identity, reason = compose(anchor, field, (180, 140))
    assert reason is None
    np.testing.assert_array_equal(identity, anchor)

    field[3:8, 3:6, 1] = 0.015
    changed, reason = compose(anchor, field, (180, 140))
    assert reason is None and not np.array_equal(changed, anchor)
    np.testing.assert_array_equal(changed[[0, -1]], anchor[[0, -1]])
    np.testing.assert_array_equal(changed[:, [0, -1]], anchor[:, [0, -1]])

    refused, reason = compose(anchor, 10 * field, (180, 140))
    assert reason == "material trust region"
    np.testing.assert_array_equal(refused, anchor)


def test_chroma_never_invents_gains_without_paper_or_neutral_correction():
    from research.raw_v4_methods.chroma import chroma_fields

    image = np.full((20, 22, 3), [0.8, 0.55, 0.6], dtype=np.float32)
    seed = np.ones(image.shape[:2], dtype=bool)
    for field in chroma_fields(
        image, np.ones_like(seed, dtype=np.float32), seed
    ).values():
        np.testing.assert_array_equal(field, 0)

    positive = np.full_like(seed, 2, dtype=np.float32)
    for field in chroma_fields(image, positive, seed).values():
        assert (field[..., 0] < field[..., 1]).all()
        assert np.max(np.abs(field - np.log(2))) <= 0.141


def test_gain_headroom_preserves_invalid_and_saturated_pixels():
    pytest.importorskip("torch")
    from research.raw_v4_methods.inference import apply_log_gain

    image = np.full((12, 14, 3), [0.6, 0.75, 0.9], dtype=np.float32)
    image[3, 4, :] = [0.1, 1.0, 0.6]
    valid = np.ones(image.shape[:2], dtype=bool)
    valid[:, :2] = False
    rgb = apply_log_gain(image, valid, np.full_like(image, np.log(4)))
    np.testing.assert_array_equal(rgb[:, :2], image[:, :2])
    np.testing.assert_array_equal(rgb[3, 4], image[3, 4])
    assert (np.rint(rgb[valid] * 255) == 255).sum() == 1


def test_gain_model_output_matches_dense_training_target():
    torch = pytest.importorskip("torch")
    from research.raw_v4_methods.models import GainField

    with torch.backends.mkldnn.flags(enabled=False), torch.no_grad():
        image = torch.ones((2, 3, 45, 31))
        gain = GainField()(image, image[:, :1])
    assert gain.shape == image.shape
