"""Analytic checks for RGB-only source regions and triangle transfer."""

import numpy as np
import pytest

from oneshotscan.geometry.source_regions import (
    TriangleTransfer,
    edge_coordinates,
    pixel_coordinates,
    source_overview,
    source_regions,
)


def square():
    return np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)


@pytest.mark.parametrize("value,expected", [(1 + 1.2e-7, 1), (-1.2e-7, 0)])
def test_overview_contains_only_tiny_area_resampling_roundoff(
    monkeypatch, value, expected
):
    import oneshotscan.geometry.source_regions as implementation

    image = np.ones((64, 64, 3), dtype=np.float32)
    resized = np.full((32, 32, 3), value, dtype=np.float32)
    monkeypatch.setattr(implementation.cv2, "resize", lambda *args, **kwargs: resized)
    measured = source_overview(image, image_edge=32)
    np.testing.assert_array_equal(measured, np.full_like(resized, expected))


def test_overview_rejects_material_resampling_range_errors(monkeypatch):
    import oneshotscan.geometry.source_regions as implementation

    image = np.ones((64, 64, 3), dtype=np.float32)
    resized = np.full((32, 32, 3), 1.01, dtype=np.float32)
    monkeypatch.setattr(implementation.cv2, "resize", lambda *args, **kwargs: resized)

    with pytest.raises(ValueError, match="numerical range tolerance"):
        source_overview(image, image_edge=32)


def test_pixel_centers_round_trip_through_edge_coordinates():
    pixels = np.array([[0, 0], [1079, 1919], [315.25, 816.75]])
    normalized = edge_coordinates(pixels, (1920, 1080))
    np.testing.assert_allclose(normalized[0], [0.5 / 1080, 0.5 / 1920])
    np.testing.assert_allclose(pixel_coordinates(normalized, (1920, 1080)), pixels)


def test_affine_triangle_transfer_is_exact_on_all_supported_queries():
    domain = square()
    matrix = np.array([[0.4, 0.1], [-0.2, 0.7]])
    values = domain @ matrix.T + [0.1, 0.2]
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    queries = np.random.default_rng(31).uniform(0, 1, (17, 13, 2))
    measured, supported = TriangleTransfer(domain, values, faces)(queries)
    assert supported.all()
    np.testing.assert_allclose(measured, queries @ matrix.T + [0.1, 0.2], atol=1e-14)


def test_transfer_keeps_outside_queries_unsupported_even_with_target_extension():
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    transfer = TriangleTransfer(square(), square(), faces)
    query = np.array([[0.5, 0.5], [-0.2, 0.3]])
    values, supported = transfer(query)
    assert supported.tolist() == [True, False]
    assert np.isnan(values[1]).all()
    extended, still_supported = transfer(query, extrapolate=True)
    np.testing.assert_array_equal(supported, still_supported)
    np.testing.assert_allclose(extended, query, atol=1e-14)


def test_exact_search_recovers_long_triangle_far_from_its_centroid():
    long = np.array([[0, 0], [100, 0], [0, 1]], dtype=float)
    local = []

    for index in range(30):
        x = index / 100
        local.extend([[x, 2], [x + 0.001, 2], [x, 2.001]])

    points = np.concatenate((long, local))
    faces = np.arange(len(points)).reshape(-1, 3)
    query = np.array([[0.01, 0.1]])
    values, supported = TriangleTransfer(points, points, faces)(query)
    assert supported.all()
    np.testing.assert_allclose(values, query, atol=1e-14)


def test_reflection_is_supported_when_it_is_the_global_orientation():
    domain = square()
    values = domain * [-1, 1] + [1, 0]
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    result, supported = TriangleTransfer(domain, values, faces, reject_flips=True)(
        np.array([[0.2, 0.3]])
    )
    assert supported.all()
    np.testing.assert_allclose(result, [[0.8, 0.3]])


def test_rgb_regions_cover_the_complete_source_frame_and_are_repeatable():
    image = np.full((64, 80, 3), 0.3, dtype=np.float32)
    image[12:52, 16:64] = 0.9
    first = source_regions(image, region_size=8)
    second = source_regions(image, region_size=8)
    np.testing.assert_array_equal(first.points, second.points)
    np.testing.assert_array_equal(first.neighbors, second.neighbors)
    assert first.attributes.shape == (len(first.points), 7)
    assert first.neighbors.shape == (len(first.points), 12)
    assert np.isfinite(first.attributes).all()
    assert first.neighbors.min() >= 0
    assert first.neighbors.max() < len(first.points)
    assert first.labels.shape == image.shape[:2]
    transferred, supported = TriangleTransfer(first.points, first.points, first.faces)(
        square()
    )
    assert supported.all()
    np.testing.assert_allclose(transferred, square(), atol=1e-14)


@pytest.mark.parametrize("region_size", [0, 2, 3.5, True])
def test_invalid_region_sizes_are_rejected(region_size):
    image = np.zeros((32, 32, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="region size"):
        source_regions(image, region_size=region_size)


def test_nonfinite_or_invalid_triangle_vertices_are_rejected():
    values = square()
    values[0, 0] = np.nan

    with pytest.raises(ValueError, match="Finite paired"):
        TriangleTransfer(square(), values, np.array([[0, 1, 2]]))

    with pytest.raises(ValueError, match="indices"):
        TriangleTransfer(square(), square(), np.array([[0, 1, 9]]))


def test_degenerate_transfer_is_rejected():
    points = np.zeros((3, 2))

    with pytest.raises(ValueError, match="nondegenerate"):
        TriangleTransfer(points, points, np.array([[0, 1, 2]]))
