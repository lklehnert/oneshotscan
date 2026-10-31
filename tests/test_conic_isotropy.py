import cv2
import numpy as np
import pytest

import oneshotscan.geometry.conic_isotropy as conics


def test_ellipse_covariance_preserves_axes_and_rotation():
    center, covariance = conics.ellipse_covariance(((10, 20), (40, 20), 90))
    np.testing.assert_array_equal(center, [10, 20])
    np.testing.assert_allclose(covariance, [[100, 0], [0, 400]], atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.det(conics.normalized_covariance(covariance)), 1
    )


def test_metric_isotropy_detects_and_removes_known_local_affine_distortion():
    affine = np.array([[1.3, 0.2], [-0.1, 0.8]])
    covariance = affine @ affine.T
    correct = conics.metric_isotropy_residual(np.linalg.inv(affine), covariance)
    wrong = conics.metric_isotropy_residual(np.eye(2), covariance)
    np.testing.assert_allclose(correct, 0, atol=1e-15)
    assert np.linalg.norm(wrong) > 0.2


def test_chart_sampling_preserves_linear_values_jacobians_and_edges():
    nodes = conics.chart_nodes((9, 7))
    matrix = np.array([[0.8, 0.1], [-0.05, 1.1]])
    offset = np.array([0.04, -0.03])
    field = nodes @ matrix.T + offset
    points = np.array([[0, 0], [0.2, 0.7], [1, 1]])
    values, jacobians, _ = conics.chart_samples(field, points)
    np.testing.assert_allclose(values, points @ matrix.T + offset, atol=1e-14)
    np.testing.assert_allclose(
        jacobians, np.repeat(matrix[None], 3, axis=0), atol=1e-14
    )


def ring_observations():
    return [
        conics.RingObservation(np.array([x, y]), np.eye(2) * 100, 1.0, 0, 0, 0)
        for y in (30, 70, 110, 150, 180)
        for x in (30, 90, 150, 210, 270)
    ]


def test_joint_fit_infers_aspect_from_circular_observations_without_page_dimensions():
    field, aspect, diagnostics = conics.fit_conic_chart(
        ring_observations(), (201, 301), 0.9, grid_hw=(7, 7)
    )
    assert aspect == pytest.approx(1.5, abs=0.03)
    assert (
        diagnostics["final_conic_residual_rms"]
        < diagnostics["initial_conic_residual_rms"] * 0.1
    )
    identity = conics.chart_nodes((7, 7))
    np.testing.assert_array_equal(field[[0, -1]], identity[[0, -1]])
    np.testing.assert_array_equal(field[:, [0, -1]], identity[:, [0, -1]])


def test_sparse_pattern_matches_all_finite_difference_dependencies(monkeypatch):
    original = conics.least_squares
    checked = []

    def validate(fun, initial, **kwargs):
        pattern = kwargs["jac_sparsity"].toarray().astype(bool)
        baseline = fun(initial)
        assert pattern.shape == (len(baseline), len(initial))

        for index in range(len(initial)):
            perturbed = initial.copy()
            perturbed[index] += 1e-6
            derivative = (fun(perturbed) - baseline) / 1e-6
            assert np.max(np.abs(derivative[~pattern[:, index]]), initial=0) < 1e-7

        checked.append(True)
        return original(fun, initial, **kwargs)

    monkeypatch.setattr(conics, "least_squares", validate)
    conics.fit_conic_chart(ring_observations(), (201, 301), 1.4, grid_hw=(5, 5))
    assert checked == [True]


def test_affinely_warped_printed_ring_is_detected_without_supplied_geometry():
    image = np.full((240, 320, 3), 0.9, dtype=np.float32)
    cv2.circle(image, (120, 110), 25, (0.1, 0.1, 0.1), 4, cv2.LINE_AA)
    transform = np.array([[1.15, 0.20, -20], [0.05, 0.9, 5]], dtype=np.float32)
    observed = cv2.warpAffine(image, transform, (320, 240), borderValue=(0.9, 0.9, 0.9))
    rings = conics.detect_concentric_rings(observed)
    assert len(rings) >= 1
    expected = transform @ [120, 110, 1]
    assert min(np.linalg.norm(item.center_xy - expected) for item in rings) < 2
    assert all(0 < item.score <= 1 for item in rings)


def test_blank_or_unsupported_photograph_supplies_no_conic_observations():
    image = np.full((180, 240, 3), 0.9, dtype=np.float32)
    assert conics.detect_concentric_rings(image) == []
    cv2.circle(image, (120, 90), 22, (0.1, 0.1, 0.1), 4)
    assert (
        conics.detect_concentric_rings(image, np.zeros(image.shape[:2], dtype=bool))
        == []
    )


def test_no_rings_leave_all_material_edges_and_initial_aspect_unchanged():
    field, aspect, diagnostics = conics.fit_conic_chart([], (400, 300), 0.75)
    np.testing.assert_array_equal(field, conics.chart_nodes((13, 11)))
    assert aspect == 0.75
    assert diagnostics["rings"] == 0
    np.testing.assert_allclose(
        conics.invert_conic_chart(field), conics.chart_nodes((89, 61)), atol=1e-15
    )


def test_inverse_of_nonuniform_complete_chart_is_checked():
    field = conics.chart_nodes((13, 11))
    x, y = field[..., 0].copy(), field[..., 1].copy()
    field[..., 0] += 0.03 * np.sin(np.pi * x) * np.sin(np.pi * y)
    inverse = conics.invert_conic_chart(field, output_hw=(27, 23))
    values, _, _ = conics.chart_samples(field, inverse.reshape(-1, 2))
    np.testing.assert_allclose(
        values, conics.chart_nodes((27, 23)).reshape(-1, 2), atol=1e-7
    )


@pytest.mark.parametrize(
    "covariance",
    [np.eye(3), np.diag([-1, -1]), np.diag([1, 0]), np.full((2, 2), np.nan)],
)
def test_invalid_conic_covariances_are_rejected(covariance):
    with pytest.raises(ValueError, match="matrices|positive definite"):
        conics.normalized_covariance(covariance)


def test_foldovers_and_outside_chart_samples_are_rejected():
    field = conics.chart_nodes((7, 5))
    field[..., 0] = 1 - field[..., 0]

    with pytest.raises(ValueError, match="foldover"):
        conics.invert_conic_chart(field)

    with pytest.raises(ValueError, match="unit page"):
        conics.chart_samples(conics.chart_nodes((7, 5)), [[1.1, 0.5]])
