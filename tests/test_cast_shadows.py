import cv2
import numpy as np
import pytest

from oneshotscan.geometry.cast_shadows import (
    _fit_projected_light,
    _unique_matching,
    cast_shadow_evidence,
    ray_pair_residuals,
)


def synthetic_page(*, shadow):
    scale = 4
    photo = np.full((256 * scale, 320 * scale, 3), 0.65, dtype=np.float32)
    page = np.array([[70, 50], [250, 50], [250, 200], [70, 200]], dtype=float)

    if shadow:
        projected_light = np.array([20, 20])
        projected_shadow = page + 0.045 * (page - projected_light)
        cv2.fillConvexPoly(
            photo, np.rint(projected_shadow * scale).astype(np.int32), (0.3, 0.3, 0.3)
        )

    cv2.fillConvexPoly(photo, np.rint(page * scale).astype(np.int32), (0.9, 0.9, 0.9))
    return cv2.resize(photo, (320, 256), interpolation=cv2.INTER_AREA)


def test_uniform_background_does_not_become_a_cast_shadow():
    evidence = cast_shadow_evidence(synthetic_page(shadow=False), contour_nodes=256)
    assert len(evidence.page_points) == 256
    assert len(evidence.shadow_points) == 0
    assert len(evidence.selected_pairs) == 0
    assert evidence.summary["boundary_candidate_fraction"] == 0
    assert evidence.summary["status"] == "no_shadow_associations"


def test_dark_band_and_recovery_produce_unverified_rgb_candidates():
    photo = synthetic_page(shadow=True)
    original = photo.copy()
    evidence = cast_shadow_evidence(photo, contour_nodes=256)
    assert len(evidence.shadow_points) >= 8
    assert len(evidence.candidate_pairs) >= 8
    assert len(evidence.selected_pairs) >= 4
    assert evidence.summary["correspondences_verified"] is False
    assert 0 < evidence.summary["boundary_candidate_fraction"] < 1
    assert 0 <= evidence.summary["held_out_section_candidate_fraction"] <= 1
    assert len(np.unique(evidence.selected_pairs[:, 0])) == len(evidence.selected_pairs)
    assert len(np.unique(evidence.selected_pairs[:, 1])) == len(evidence.selected_pairs)
    np.testing.assert_array_equal(photo, original)


def test_featureless_image_keeps_the_no_page_failure():
    evidence = cast_shadow_evidence(np.full((128, 160, 3), 0.5, dtype=np.float32))
    assert evidence.summary["status"] == "page_not_found"
    assert evidence.page_points.shape == (0, 2)
    assert evidence.summary["boundary_candidate_fraction"] == 0


def test_candidate_selection_is_deterministic():
    photo = synthetic_page(shadow=True)
    first = cast_shadow_evidence(photo, contour_nodes=256)
    second = cast_shadow_evidence(photo, contour_nodes=256)
    np.testing.assert_array_equal(first.selected_pairs, second.selected_pairs)
    np.testing.assert_array_equal(first.projected_light, second.projected_light)
    assert first.summary == second.summary


def analytic_correspondences():
    angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    source = np.column_stack((100 + 50 * np.cos(angle), 100 + 35 * np.sin(angle)))
    light = np.array([350.0, -200.0])
    separation = 0.03 + 0.01 * np.sin(3 * angle)
    shadow = source + separation[:, None] * (source - light)
    pairs = np.column_stack((np.arange(len(source)), np.arange(len(source))))
    return source, shadow, pairs, light


def test_common_light_fit_supports_held_out_exact_pairs_and_outliers():
    source, shadow, pairs, light = analytic_correspondences()
    wrong_pairs = pairs.copy()
    wrong_pairs[:, 1] = np.roll(wrong_pairs[:, 1], 17)
    proposals = np.concatenate((pairs, wrong_pairs))
    inferred, selected, _ = _fit_projected_light(
        source, shadow, proposals, np.ones(len(shadow)), np.random.default_rng(1741), 2
    )
    assert inferred is not None
    np.testing.assert_allclose(inferred[:2] / inferred[2], light, atol=1e-8)
    assert len(selected) == len(pairs)
    assert ray_pair_residuals(source, shadow, selected, inferred).max() < 1e-9


def test_directional_light_can_be_a_projective_point_at_infinity():
    source, _, pairs, _ = analytic_correspondences()
    shadow = source + [7, 5]
    inferred, selected, _ = _fit_projected_light(
        source, shadow, pairs, np.ones(len(shadow)), np.random.default_rng(1741), 2
    )
    assert inferred is not None
    assert abs(inferred[2]) < 1e-10
    assert len(selected) == len(pairs)
    assert ray_pair_residuals(source, shadow, selected, inferred).max() < 1e-9


def test_unique_selection_does_not_reuse_a_shadow_or_page_point():
    pairs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    chosen = _unique_matching(pairs, np.array([0.9, 0.8, 0.7, 0.6]))
    np.testing.assert_array_equal(pairs[chosen], [[0, 0], [1, 1]])


@pytest.mark.parametrize("fault", ["nan", "too_small", "bad_sampling"])
def test_invalid_shadow_detection_inputs_are_rejected(fault):
    photo = synthetic_page(shadow=False)
    options = {}

    if fault == "nan":
        photo[0, 0, 0] = np.nan
    elif fault == "too_small":
        photo = photo[:16]
    else:
        options["contour_nodes"] = 3

    with pytest.raises(ValueError):
        cast_shadow_evidence(photo, **options)
