import numpy as np

from oneshotscan.evaluation.mapping_connection_control import (
    audit_capture,
    errors_with_support,
)
from oneshotscan.evaluation.photo_geometry import unit_lattice


def test_unsupported_points_receive_native_source_penalties():
    expected = unit_lattice((5, 5)) * [79, 59]
    predicted = expected.copy()
    predicted[0, 0] = [-1, 0]
    source, equivalent, supported = errors_with_support(predicted, expected, (60, 80))
    assert source[0, 0] == 100
    np.testing.assert_allclose(equivalent[0, 0], np.hypot(320, 320))
    assert supported.sum() == 24
    assert np.count_nonzero(source) == 1


def test_quadratic_native_control_keeps_all_arms_and_units():
    xy = unit_lattice((89, 61))
    xy[..., 0] = 10 + 50 * xy[..., 0] + 3 * xy[..., 1] ** 2
    xy[..., 1] = 10 + 35 * xy[..., 1]
    records, errors, arrays = audit_capture(xy, (60, 80), (13, 11), seed=2)
    assert len(errors) == 6
    assert records["exact_connection"]["supported_fraction"] == 1
    assert records["exact_connection"]["error_source_px_all_sites"]["p95"] < 0.01
    assert arrays["exact_connection"].shape == (13, 11, 2)
    assert errors["exact_connection"]["source_px"].shape == (177, 121)
    # The affine gauge replaces 3*v**2 with 3*v, whose maximum error is 0.75.
    zero_error = records["zero_connection"]["error_source_px_all_sites"]
    assert 0.7 < zero_error["p95"] < 0.75
    np.testing.assert_allclose(zero_error["maximum"], 0.75, atol=1e-8)
