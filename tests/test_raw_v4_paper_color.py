import numpy as np

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from research.raw_v4_methods.paper_color import (
    paper_color_arms,
    paper_color_scores,
    render_signed_field,
)


def test_signed_field_preserves_chroma_correction_under_headroom_limit():
    raw = np.float32([[[0.92, 0.98, 0.97], [0.50, 0.50, 0.46]]])
    support = np.array([[True, False]])
    field = np.broadcast_to(np.float32([0.5, -0.1, 0.1]), raw.shape)
    result = render_signed_field(raw, support, field)

    assert result.applied_gain[0, 0, 1] < 1
    assert result.corrected[0, 0].max() <= 254.5 / 255
    np.testing.assert_array_equal(result.corrected[~support], raw[~support])
    np.testing.assert_array_equal(result.requested_log_gain[~support], 0)
    np.testing.assert_allclose(
        srgb_to_linear(result.corrected),
        srgb_to_linear(raw) * result.applied_gain,
        atol=1e-6,
    )


def test_white_paper_fit_recovers_step_and_colored_ink():
    raw_linear = np.full((100, 100, 3), 0.88, dtype=np.float32)
    raw_linear[35:60, 15:17] *= [0.55, 0.10, 0.06]
    raw_linear[35:60, 82:84] *= [0.05, 0.12, 0.62]
    reference = linear_to_srgb(raw_linear)
    raw_linear[:, :50] *= [0.50, 0.53, 0.73]
    raw_linear[:, 50:] *= [0.89, 0.76, 0.83]
    raw = linear_to_srgb(raw_linear)
    support = np.ones(raw.shape[:2], dtype=bool)
    result = paper_color_arms(raw, support, {})["paper-white-signed"]

    error = paper_color_scores(
        result.corrected,
        reference,
        srgb_to_linear(reference),
        srgb_to_linear(result.corrected),
    )
    assert error["neutral_paper_chroma_mae"] < 0.025
    assert error["neutral_paper_luma_mae"] < 0.027
    assert error["colored_print_chroma_mae"] < 0.015


def test_relative_color_does_not_neutralize_homogeneous_tinted_stock():
    stock = np.broadcast_to(np.float32([0.80, 0.82, 0.90]), (60, 70, 3)).copy()
    support = np.ones(stock.shape[:2], dtype=bool)
    arms = paper_color_arms(stock, support, {"identity": np.zeros_like(stock)})

    np.testing.assert_allclose(
        arms["identity-paper-consistent"].corrected, stock, atol=1e-5
    )
    assert np.ptp(arms["identity-paper-neutral"].corrected[30, 35]) < 0.01


def test_unsupported_paper_does_not_invent_white():
    raw = np.full((60, 60, 3), 0.01, dtype=np.float32)
    arms = paper_color_arms(raw, np.ones(raw.shape[:2], dtype=bool), {})
    np.testing.assert_array_equal(arms["paper-white-signed"].corrected, raw)
