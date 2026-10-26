import numpy as np
import pytest

from oneshotscan.geometry import rgb_rectification as rectification


def curved_page():
    import cv2

    v, u = np.meshgrid(np.linspace(0, 1, 89), np.linspace(0, 1, 61), indexing="ij")
    x = (
        25
        + 100 * u
        + 10.920852332610878 * np.sin(np.pi * v)
        + 2.425280587039765 * np.sin(2 * np.pi * v) * u
    )
    y = 25 + 150 * v + 9.367964547312116 * np.sin(2 * np.pi * u) * (1 - v)
    grid = np.stack((x, y), axis=-1)
    loop = np.concatenate((grid[0], grid[1:, -1], grid[-1, -2::-1], grid[-2:0:-1, 0]))
    mask = np.zeros((211, 171), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(loop).astype(np.int32)], 1)
    return {"mask": mask.astype(bool)}, grid


def test_continuous_projection_preserves_subpixel_progress():
    arc = np.array([[0, 0], [4, 0], [4, 3]], dtype=float)
    points = np.array([[0, 0], [0.2, 0.1], [0.5, 0.1], [4, 1], [4, 3]])
    side = rectification._page_side(arc, points, continuous=True)
    np.testing.assert_allclose(side.distance, [0, 0.2, 0.5, 5, 7])
    np.testing.assert_allclose(side.sample(0.25), [0.2, 0])


def test_natural_pixel_staircase_recovers_without_losing_page_coverage():
    boundary, grid = curved_page()

    with pytest.raises(ValueError, match="folds or overlaps"):
        rectification._render_rgb_map(
            boundary["mask"],
            grid,
            (321, 221),
            128,
            continuous=False,
            simplification=0,
        )

    backward = rectification.rgb_backward_map(boundary, grid, (321, 221))
    assert backward.diagnostics["boundary_curve_attempts"] == 2
    assert backward.diagnostics["boundary_simplification_source_px"] == 0.75
    assert backward.diagnostics["predicted_mask_footprint_coverage"] >= 0.995
    assert backward.source_mask is boundary["mask"]
    assert np.r_[
        backward.valid[0],
        backward.valid[-1],
        backward.valid[:, 0],
        backward.valid[:, -1],
    ].all()


def test_recovered_map_is_independent_of_tile_partition():
    boundary, grid = curved_page()
    expected = rectification.rgb_backward_map(boundary, grid, (321, 221))

    for tile_rows in (1, 7, 320, 400):
        actual = rectification.rgb_backward_map(
            boundary, grid, (321, 221), tile_rows=tile_rows
        )
        np.testing.assert_array_equal(actual.xy, expected.xy)
        np.testing.assert_array_equal(actual.valid, expected.valid)


def test_legacy_accepted_map_stays_bitexact():
    boundary, grid = curved_page()
    rows, columns = np.meshgrid(
        np.linspace(25, 175, 17), np.linspace(25, 125, 12), indexing="ij"
    )
    grid = np.stack((columns, rows), axis=-1)
    boundary["mask"][:] = False
    boundary["mask"][25:176, 25:126] = True
    legacy = rectification._render_rgb_map(
        boundary["mask"],
        grid,
        (301, 201),
        128,
        continuous=False,
        simplification=0,
    )
    actual = rectification.rgb_backward_map(boundary, grid, (301, 201))
    np.testing.assert_array_equal(actual.xy, legacy.xy)
    np.testing.assert_array_equal(actual.valid, legacy.valid)
    assert actual.diagnostics["boundary_curve_attempts"] == 1


def test_every_retry_keeps_full_page_coverage_check(monkeypatch):
    boundary, grid = curved_page()
    calls = []

    def omit_footprint(*args, **kwargs):
        calls.append(1)

    monkeypatch.setattr(rectification.cv2, "fillPoly", omit_footprint)

    with pytest.raises(ValueError):
        rectification.rgb_backward_map(boundary, grid, (321, 221))

    # The continuous candidates reach footprint validation and still fail.
    assert calls


def test_every_retry_keeps_visible_margin_requirement():
    boundary, grid = curved_page()
    boundary["mask"][0, 50] = True

    with pytest.raises(ValueError, match="visible margins"):
        rectification.rgb_backward_map(boundary, grid, (321, 221))


def test_boundary_precheck_matches_full_derivative_field():
    boundary, grid = curved_page()
    sides = rectification.boundary_sides(
        boundary["mask"], grid, continuous=True, simplification=0.75
    )
    spec = rectification.GridSpec(*grid.shape[:2])
    interpolator = rectification.BilinearGridMap.prepare(spec, grid.reshape(-1, 2))
    material_v = np.linspace(0, 1, 321)
    material_u = np.linspace(0, 1, 221)
    v, u = np.meshgrid(material_v, material_u, indexing="ij")
    _, valid = rectification._corrected_tile(interpolator, sides, v, u)
    expected = bool(np.r_[valid[0], valid[-1], valid[:, 0], valid[:, -1]].all())
    assert (
        rectification._boundary_is_valid(interpolator, sides, material_v, material_u)
        == expected
    )
