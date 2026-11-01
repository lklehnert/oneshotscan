import numpy as np
import pytest

from oneshotscan.evaluation.chart_gauge_audit import (
    canonical_samples,
    corners,
    inspect_chart,
    native_protocol_xy,
    nearest_switch_degrees,
    origin,
    restore_native_xy,
    rotate_source,
    rotation_label_jump,
)


def rectangle():
    x, y = np.meshgrid(np.linspace(-120, 120, 9), np.linspace(-200, 200, 13))
    return np.stack((x, y), axis=-1)


def test_axis_aligned_rectangle_switches_at_45_degrees():
    assert nearest_switch_degrees(rectangle()) == pytest.approx(45)


def test_nearest_active_crossing_tracks_source_rotation():
    chart = rotate_source(rectangle(), np.radians(44.9))
    assert nearest_switch_degrees(chart) == pytest.approx(0.1, abs=1e-9)
    assert origin(chart) != origin(rotate_source(chart, np.radians(0.2)))


def test_discontinuous_label_change_survives_undoing_source_rotation():
    chart = rotate_source(rectangle(), np.radians(44.9))
    assert rotation_label_jump(chart, 0.05).max() < 1e-10
    assert np.median(rotation_label_jump(chart, 0.2)) > 100


def test_chart_orbit_still_contains_exact_geometry_across_crossing():
    chart = rotate_source(rectangle(), np.radians(44.9))
    changed = rotate_source(chart, np.radians(0.2))
    restored = rotate_source(changed, -np.radians(0.2))
    np.testing.assert_allclose(restored, chart, atol=1e-10)
    assert canonical_samples(chart).shape == (33, 25, 2)


def test_native_frame_restoration_uses_pixel_centers():
    chart = rectangle() + 250
    native = restore_native_xy(chart, (640, 640), (1920, 1080))
    expected = (chart + 0.5) * [1080 / 640, 3] - 0.5
    np.testing.assert_array_equal(native, expected)


def test_native_and_square_frames_can_select_different_origins():
    chart = rotate_source(rectangle(), np.radians(40)) + 300
    record = inspect_chart(chart, (640, 640), (1920, 1080))
    assert any(record["native_square_origin_disagreement_by_quarter_turn"])


def test_translation_does_not_change_gauge_or_margin():
    chart = rotate_source(rectangle(), np.radians(37))
    shifted = chart + [815, -129]
    assert origin(chart) == origin(shifted)
    assert nearest_switch_degrees(chart) == pytest.approx(
        nearest_switch_degrees(shifted)
    )


def test_protocol_geometry_preserves_rng_and_pixel_frame():
    chart = rectangle() + [540, 960]
    points, shape = native_protocol_xy(chart, (1920, 1080), 5)
    rng = np.random.default_rng(10005)
    turns = int(rng.integers(4))
    expected = chart.copy()
    height, width = 1920, 1080

    for _ in range(turns):
        expected = np.stack((expected[..., 1], width - 1 - expected[..., 0]), axis=-1)
        height, width = width, height

    scale, _ = rng.uniform(0.65, 1.02, 2)
    expected = expected * scale + (np.array([width, height]) - 1) * (1 - scale) / 2
    np.testing.assert_array_equal(points, expected)
    assert shape == (height, width)


@pytest.mark.parametrize("chart", [np.zeros((2, 2, 2)), np.zeros((4, 2))])
def test_degenerate_charts_are_rejected(chart):
    with pytest.raises(ValueError):
        nearest_switch_degrees(chart)


def test_nonfinite_chart_is_rejected():
    chart = rectangle()
    chart[2, 2, 0] = np.nan

    with pytest.raises(ValueError):
        corners(chart)
