import numpy as np
import pytest

from oneshotscan.geometry.whitespace_paths import (
    PageCurves,
    coons_sample,
    detect_corridors,
    scanline_geometry,
    trace_corridor,
)


def rectangle():
    t = np.linspace(0, 1, 32)
    top = np.column_stack((20 + 199 * t, np.full_like(t, 20)))
    right = np.column_stack((np.full_like(t, 219), 20 + 139 * t))
    bottom = np.column_stack((20 + 199 * t, np.full_like(t, 159)))
    left = np.column_stack((np.full_like(t, 20), 20 + 139 * t))
    return PageCurves(top, right, bottom, left, np.ones((180, 240), dtype=bool))


def test_boundary_patch_reproduces_all_four_sides_and_corners():
    boundary = rectangle()
    t = np.linspace(0, 1, 51)
    top = coons_sample(boundary, np.column_stack((t, np.zeros_like(t))))
    left = coons_sample(boundary, np.column_stack((np.zeros_like(t), t)))
    np.testing.assert_allclose(top[:, 0], 20 + 199 * t)
    np.testing.assert_allclose(top[:, 1], 20)
    np.testing.assert_allclose(left[:, 0], 20)
    np.testing.assert_allclose(left[:, 1], 20 + 139 * t)


def test_quarter_turn_preserves_the_same_complete_source_page():
    boundary = rectangle()
    points = np.array([[0.2, 0.3], [0.8, 0.7], [0, 0], [1, 1]])
    expected = coons_sample(boundary, np.column_stack((1 - points[:, 1], points[:, 0])))
    actual = coons_sample(boundary.quarter_turn(), points)
    np.testing.assert_allclose(actual, expected)


def test_dynamic_path_bends_around_an_interrupted_corridor():
    cost = np.ones((80, 120))
    cost[38:43] = 0
    cost[30:51, 55:65] = 20
    path = trace_corridor(cost, 10, 40, radius=24)
    rows = np.rint(path).astype(int)
    assert np.max(np.abs(path - 40)) > 8
    assert np.mean(cost[rows, np.arange(120)] >= 20) < 0.02


def test_curved_corridors_are_detected_and_do_not_cross():
    height, width = 160, 240
    chart = np.full((height, width, 3), 0.95, dtype=np.float32)
    x = np.arange(width)
    bend = 10 * np.sin(2 * np.pi * x / width)

    for level in (30, 60, 90, 120):
        y = np.rint(level + bend).astype(int)

        for offset in range(-2, 3):
            chart[y + offset, x] = 0.1

    paths, records, _ = detect_corridors(chart)
    assert len(paths) >= 2
    assert sum(record["selected"] for record in records) == len(paths)
    assert (np.diff(np.stack(paths), axis=0) >= 2).all()


def test_unequal_line_spacing_keeps_the_complete_rectangle():
    boundary = rectangle()
    paths = (np.full(200, 20.0), np.full(200, 80.0))
    grid, ratio, cues, levels = scanline_geometry(boundary, paths, (140, 200))
    np.testing.assert_allclose(levels, [0, 20 / 139, 80 / 139, 1])
    np.testing.assert_allclose(
        grid[[0, 0, -1, -1], [0, -1, -1, 0]],
        [[20, 20], [219, 20], [219, 159], [20, 159]],
    )
    assert ratio == pytest.approx(199 / 139)
    assert len(cues) > 0


def test_crossing_paths_are_explicitly_rejected():
    x = np.linspace(0, 1, 200)

    with pytest.raises(ValueError):
        scanline_geometry(rectangle(), (20 + 100 * x, 120 - 100 * x), (140, 200))
