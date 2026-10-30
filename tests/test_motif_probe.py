"""Post-inference scoring controls for new repeated-motif constraints."""

import numpy as np
import pytest

from oneshotscan.evaluation.motif_probe import (
    save_rgb_matches,
    score_matches,
    score_motif_locations,
)
from oneshotscan.evaluation.photo_geometry import sample_grid, unit_lattice
from oneshotscan.geometry.repeated_motifs import MotifMatch, PrintedMotif


def reference_fixture():
    uv = unit_lattice((41, 31))
    return uv @ np.array([[650.0, 30.0], [80.0, 1000.0]]) + np.array([100, 150])


def motif_at(reference, uv, scale=1.0):
    center = sample_grid(reference, np.asarray([uv]))[0]
    transform = np.diag([scale, scale, 1.0])
    transform[:2, 2] = center - scale * 24
    return PrintedMotif(
        center, transform, np.zeros((48, 48), np.float32), np.zeros(256), 0
    )


def selected_match():
    return MotifMatch(
        0,
        1,
        np.eye(3),
        np.eye(3),
        1.0,
        0.0,
        triangle_cycles=1,
        triangle_cycle_rms=0.0,
    )


def test_inverse_locations_and_jacobians_in_source_pixels():
    reference = reference_fixture()
    expected_uv = np.array([[0.2, 0.3], [0.75, 0.8]])
    motifs = [motif_at(reference, uv) for uv in expected_uv]
    actual_uv, jacobians, valid = score_motif_locations(motifs, reference)

    assert valid.all()
    np.testing.assert_allclose(actual_uv, expected_uv, atol=1e-7)
    expected_jacobian = np.array([[650, 80], [30, 1000]])
    np.testing.assert_allclose(
        jacobians, np.repeat(expected_jacobian[None], 2, axis=0), atol=1e-5
    )


def test_flat_same_font_affines_score_zero_with_explicit_sparse_coverage():
    reference = reference_fixture()
    motifs = [motif_at(reference, uv) for uv in ((0.2, 0.3), (0.75, 0.8))]
    summary, records = score_matches(motifs, [selected_match()], reference)

    assert summary["cycle_selected_pairs"] == 1
    assert summary["cycle_selected_pairs_outside_geometry_support"] == 0
    assert summary["page_16x16_bins_with_selected_cue_fraction"] == 2 / 256
    assert summary["raw_affine_residual_at_10px_probe"]["maximum"] < 1e-6
    assert summary["distance_to_nearest_selected_cue_source_px"]["p95"] > 100
    assert records[0]["geometry_supported"]


def test_font_scale_ambiguity_remains_in_raw_residual():
    reference = reference_fixture()
    motifs = [motif_at(reference, (0.2, 0.3)), motif_at(reference, (0.75, 0.8), 2)]
    summary, _ = score_matches(motifs, [selected_match()], reference)

    assert summary["raw_affine_residual_at_10px_probe"]["median"] == pytest.approx(10)
    assert summary["area_normalized_residual_at_10px_probe"]["maximum"] < 1e-6


def test_selected_outside_page_pair_is_retained_as_unsupported():
    reference = reference_fixture()
    first = motif_at(reference, (0.2, 0.3))
    second = motif_at(reference, (0.75, 0.8))
    second.source_xy = np.array([-50.0, -50.0])
    summary, records = score_matches([first, second], [selected_match()], reference)

    assert summary["cycle_selected_pairs"] == 1
    assert summary["cycle_selected_pairs_outside_geometry_support"] == 1
    assert summary["page_16x16_bins_with_selected_cue_fraction"] == 0
    assert summary["raw_affine_residual_at_10px_probe"]["median"] is None
    assert not records[0]["geometry_supported"]


def test_empty_constraints_and_noncyclic_match_do_not_claim_coverage():
    reference = reference_fixture()
    summary, records = score_matches([], [], reference)

    assert records == []
    assert summary["cycle_selected_pairs"] == 0
    assert summary["page_16x16_bins_with_selected_cue_fraction"] == 0
    motifs = [motif_at(reference, uv) for uv in ((0.2, 0.3), (0.75, 0.8))]
    match = selected_match()
    match.triangle_cycles = 0
    summary, records = score_matches(motifs, [match], reference)

    assert summary["registered_pairs"] == 1
    assert summary["cycle_selected_pairs"] == 0
    assert not records[0]["selected_by_rgb_cycle_rule"]


def test_score_png_clips_roundoff_and_raw_constraint_score_is_preserved(tmp_path):
    reference = reference_fixture()
    motifs = [motif_at(reference, uv) for uv in ((0.2, 0.3), (0.75, 0.8))]
    motifs[0].source_xy = np.array([20.0, 20.0])
    motifs[1].source_xy = np.array([45.0, 45.0])
    match = selected_match()
    match.correlation = 1.000001
    photo = np.full((64, 64, 3), 0.8, dtype=np.float32)
    output = tmp_path / "case"
    save_rgb_matches(output, photo, motifs, [match])

    assert (output / "actual-motif-score-locations.png").is_file()

    with np.load(output / "rgb-only-constraints.npz", allow_pickle=False) as arrays:
        assert arrays["match_correlation"][0] == match.correlation
