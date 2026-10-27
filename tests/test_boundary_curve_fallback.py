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


def test_template_speed_resolves_ambiguous_nearest_point_order():
    arc = np.array([[0, 0], [10, 0]], dtype=float)
    predicted = np.array([[0, 0], [8, 0.1], [6, 0.2], [4, 0.3], [2, 0.4], [10, 0]])

    with pytest.raises(ValueError, match="monotone correspondence"):
        rectification._page_side(arc, predicted, continuous=True)

    side = rectification._page_side(
        arc, predicted, continuous=True, correspondence="template_speed"
    )
    lengths = np.r_[0, np.linalg.norm(np.diff(predicted, axis=0), axis=-1).cumsum()]
    np.testing.assert_allclose(side.distance, lengths / lengths[-1] * 10)
    np.testing.assert_array_equal(side.parameter, np.linspace(0, 1, len(predicted)))
    np.testing.assert_array_equal(side.sample(0), arc[0])
    np.testing.assert_array_equal(side.sample(1), arc[-1])
    assert (np.diff(side.distance) > 0).all()


def test_template_speed_keeps_dense_subpixel_side_samples():
    arc = np.array([[0, 0], [3, 0]], dtype=float)
    predicted = np.stack((np.linspace(0, 3, 257), np.zeros(257)), axis=-1)
    side = rectification._page_side(
        arc, predicted, continuous=True, correspondence="template_speed"
    )
    assert len(side.distance) == 257
    np.testing.assert_allclose(side.sample(side.parameter), predicted)


@pytest.mark.parametrize("tile_rows", [1, 7, 128, 400])
def test_monotone_retry_keeps_topology_and_full_boundary(monkeypatch, tile_rows):
    boundary, grid = curved_page()
    original_side = rectification._page_side

    def ambiguous_projection(arc, predicted, **settings):
        if settings.get("correspondence") == "projected":
            raise ValueError("Simulated ambiguous nearest-point association")

        return original_side(arc, predicted, **settings)

    monkeypatch.setattr(rectification, "_page_side", ambiguous_projection)
    backward = rectification.rgb_backward_map(
        boundary, grid, (321, 221), tile_rows=tile_rows
    )
    assert backward.diagnostics["boundary_curve_attempts"] == 4
    assert backward.diagnostics["boundary_curve_correspondence"] == "template_speed"
    assert backward.diagnostics["boundary_corner_perimeter_fraction"] == 0
    assert backward.diagnostics["predicted_mask_footprint_coverage"] >= 0.995
    assert backward.valid.mean() >= 0.98
    assert np.r_[
        backward.valid[0],
        backward.valid[-1],
        backward.valid[:, 0],
        backward.valid[:, -1],
    ].all()
    assert backward.source_mask is boundary["mask"]

    expected = rectification._render_rgb_map(
        boundary["mask"],
        grid,
        (321, 221),
        128,
        continuous=True,
        simplification=0.75,
        correspondence="template_speed",
    )
    np.testing.assert_array_equal(backward.xy, expected.xy)
    np.testing.assert_array_equal(backward.valid, expected.valid)


def test_monotone_retry_does_not_accept_collapsed_or_folded_grid():
    boundary, grid = curved_page()
    grid[20:70] = grid[69:19:-1].copy()

    with pytest.raises(ValueError):
        rectification.rgb_backward_map(boundary, grid, (321, 221))

    with pytest.raises(ValueError, match="strictly positive progress"):
        rectification._page_side(
            np.array([[0, 0], [10, 0]], dtype=float),
            np.array([[0, 0], [0, 0], [10, 0]], dtype=float),
            continuous=True,
            correspondence="template_speed",
        )


def test_boundary_retry_budget_and_corner_search_are_bounded(monkeypatch):
    boundary, grid = curved_page()
    attempts = []

    def reject_candidate(*args, **settings):
        attempts.append(settings)
        raise ValueError("Original failure" if len(attempts) == 1 else "Retry failure")

    monkeypatch.setattr(rectification, "_render_rgb_map", reject_candidate)

    with pytest.raises(ValueError, match="Original failure"):
        rectification.rgb_backward_map(boundary, grid, (321, 221))

    assert len(attempts) == 7
    assert [item["correspondence"] for item in attempts] == (
        ["projected"] * 3 + ["template_speed"] * 4
    )
    assert [item["corner_fraction"] for item in attempts] == [0] * 5 + [0.0025] * 2
