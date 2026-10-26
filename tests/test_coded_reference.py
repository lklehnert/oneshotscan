import cv2
import numpy as np
import pytest

from oneshotscan.markers.coded_reference import (
    CodedAnchor,
    coded_reference_origin,
    detect_coded_references,
    outside_reference_regions,
)
from oneshotscan.markers.coded_synthesis import overlay_reference_codes


def grid_fixture():
    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    dense_xy = np.stack((24 + 8 * column, 24 + 8 * row), axis=-1).astype(float)
    image = np.empty((760, 540, 3), dtype=np.float32)
    image[:] = [0.02, 0.18, 0.8]

    for point in dense_xy.reshape(-1, 2).astype(int):
        cv2.circle(image, tuple(point), 1, (0.10, 0.65, 0.95), -1)

    relative = np.stack((row, column), axis=-1).reshape(-1, 2)
    return image, dense_xy, relative


def decoded_fixture():
    image, dense_xy, relative = grid_fixture()
    coded, changed, records = overlay_reference_codes(image, dense_xy)
    anchors = detect_coded_references(coded)
    markers = dense_xy.reshape(-1, 2)
    keep = outside_reference_regions(markers, anchors)
    return coded, changed, records, anchors, markers[keep], relative[keep]


def test_virtual_reference_codes_are_decoded_from_pixels():
    image, dense_xy, _ = grid_fixture()
    original = image.copy()
    coded, changed, records = overlay_reference_codes(image, dense_xy)
    anchors = detect_coded_references(coded)

    assert [anchor.identifier for anchor in anchors] == [0, 1, 2, 3]
    assert all(record["rendered"] for record in records)
    assert 0 < changed.sum() < 0.03 * image.shape[0] * image.shape[1]
    assert np.isfinite(coded).all()
    assert coded.min() >= 0 and coded.max() <= 1
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(coded[~changed], original[~changed])


def test_rendering_is_deterministic_and_respects_the_visibility_mask():
    image, dense_xy, _ = grid_fixture()
    first, first_mask, _ = overlay_reference_codes(image, dense_xy)
    second, second_mask, _ = overlay_reference_codes(image, dense_xy)
    hidden, hidden_mask, records = overlay_reference_codes(
        image, dense_xy, visibility_mask=np.zeros(image.shape[:2], dtype=bool)
    )

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first_mask, second_mask)
    np.testing.assert_array_equal(hidden, image)
    assert not hidden_mask.any()
    assert all(not record["rendered"] for record in records)


def test_coded_origin_recovers_arbitrary_component_translation():
    _, _, _, anchors, markers, relative = decoded_fixture()
    offset = np.array([13, -4])
    origin, report = coded_reference_origin(
        markers, relative + offset, anchors, (89, 61)
    )

    assert origin == (-13, 4)
    assert report["verified"]
    assert len(report["eligible_reference_ids"]) == 4


def test_a_single_code_is_insufficient_for_an_absolute_origin():
    _, _, _, anchors, markers, relative = decoded_fixture()
    origin, report = coded_reference_origin(markers, relative, anchors[:1], (89, 61))

    assert origin is None
    assert not report["verified"]


def test_conflicting_independent_code_votes_fail_closed():
    _, _, _, anchors, markers, relative = decoded_fixture()
    corrupted = [CodedAnchor(0, anchors[0].corners_xy + [0, 8]), *anchors[1:]]
    origin, report = coded_reference_origin(markers, relative, corrupted, (89, 61))

    assert origin is None
    assert not report["verified"]
    assert len(report["eligible_reference_ids"]) == 4


def test_code_bits_and_quiet_zones_are_not_dot_candidates():
    _, _, _, anchors, markers, _ = decoded_fixture()
    center = anchors[0].corners_xy.mean(axis=0)
    points = np.vstack((center, anchors[0].corners_xy, markers))
    keep = outside_reference_regions(points, anchors)

    assert not keep[:5].any()
    assert keep[5:].all()


def test_duplicate_ids_in_reference_input_are_rejected():
    _, _, _, anchors, markers, relative = decoded_fixture()

    with pytest.raises(ValueError, match="unique"):
        coded_reference_origin(markers, relative, [anchors[0], anchors[0]], (89, 61))


def test_duplicate_ids_decoded_from_pixels_are_rejected():
    coded, _, _, _, _, _ = decoded_fixture()
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 48)
    patch = np.pad(marker, 8, constant_values=255).astype(np.float32) / 255.0
    coded[300:364, 250:314] = np.repeat(patch[..., None], 3, axis=-1)

    with pytest.raises(ValueError, match="more than once"):
        detect_coded_references(coded)


def test_codes_remain_decodable_after_moderate_blur_and_gain():
    coded, _, _, _, _, _ = decoded_fixture()
    degraded = cv2.GaussianBlur(coded, (3, 3), 0.6) * 0.75 + 0.03
    anchors = detect_coded_references(degraded)

    assert [anchor.identifier for anchor in anchors] == [0, 1, 2, 3]


def test_folded_over_local_code_mesh_is_not_rendered():
    image, dense_xy, _ = grid_fixture()
    dense_xy[7:9] = dense_xy[7:9][::-1]
    _, _, records = overlay_reference_codes(image, dense_xy)
    by_id = {record["id"]: record for record in records}

    assert not by_id[0]["rendered"]
    assert not by_id[1]["rendered"]
    assert by_id[2]["rendered"]
    assert by_id[3]["rendered"]


def test_invalid_reference_geometry_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        CodedAnchor(4, np.zeros((4, 2)))

    with pytest.raises(ValueError, match="nondegenerate"):
        CodedAnchor(0, np.zeros((4, 2)))

    with pytest.raises(ValueError, match="integer"):
        coded_reference_origin(np.zeros((2, 2)), np.zeros((2, 2)), [], (89, 61))


def test_graph_uses_decoded_codes_even_without_learned_anchor_votes():
    from oneshotscan.geometry.grid import GridSpec
    from oneshotscan.markers.marker_graph import match_marker_grid

    _, _, _, anchors, markers, relative = decoded_fixture()
    rows = np.arange(4, 85, 10)
    columns = np.arange(3, 58, 9)
    _, dense_xy, _ = grid_fixture()
    expected = dense_xy[np.ix_(rows, columns)].reshape(-1, 2)
    result = match_marker_grid(
        markers,
        np.ones(len(markers)),
        expected + 50000,
        GridSpec(9, 7),
        rows,
        columns,
        (89, 61),
        coded_anchors=anchors,
    )

    np.testing.assert_allclose(result.xy, expected)
    assert result.diagnostics["index_reference_verified"]
    assert result.dense_reference_verified[result.dense_confidence > 0].all()
    assert (
        max(component["anchor_votes"] for component in result.diagnostics["components"])
        == 0
    )


def test_coded_mode_never_falls_back_to_a_contour_origin():
    from oneshotscan.geometry.grid import GridSpec
    from oneshotscan.markers.marker_graph import match_marker_grid

    image, dense_xy, relative = grid_fixture()
    rows = np.arange(4, 85, 10)
    columns = np.arange(3, 58, 9)
    expected = dense_xy[np.ix_(rows, columns)].reshape(-1, 2)
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[20:733, 20:509] = True
    result = match_marker_grid(
        dense_xy.reshape(-1, 2),
        np.ones(len(relative)),
        expected,
        GridSpec(9, 7),
        rows,
        columns,
        (89, 61),
        paper_mask=mask,
        orientation_verified=True,
        coded_anchors=[],
    )

    assert not result.dense_reference_verified.any()
    assert not result.diagnostics["index_reference_verified"]


def test_cached_code_reference_provenance_survives_native_resizing():
    from oneshotscan.markers.uv_evaluation import _cached_graph

    arrays = {
        "xy": np.zeros((4, 2)),
        "confidence": np.ones(4),
        "dense_xy": np.zeros((2, 2, 2)),
        "dense_confidence": np.ones((2, 2)),
        "dense_reference_verified": np.ones((2, 2), dtype=bool),
        "reference_source": np.array("pixel-decoded ArUco IDs"),
        "reference_constraints_enabled": np.array(True),
        "reference_repaired_components": np.array(1),
    }
    graph = _cached_graph(arrays, (760, 540))

    assert graph.diagnostics["reference_source"] == "pixel-decoded ArUco IDs"
    assert graph.dense_reference_verified.all()
    assert graph.diagnostics["reference_constraint_repair"] == {
        "enabled": True,
        "repaired_components": 1,
    }


def test_ambiguous_observed_code_probes_reject_an_otherwise_agreeing_component():
    _, _, _, anchors, markers, relative = decoded_fixture()
    corrupted = relative.copy()
    # A local count slip near the fourth corner must not be discarded merely
    # because the other three codes still agree on a global translation.
    slip = (corrupted[:, 0] >= 80) & (corrupted[:, 1] >= 50)
    corrupted[slip, 0] += 1
    origin, report = coded_reference_origin(markers, corrupted, anchors, (89, 61))

    assert origin is None
    assert not report["verified"]
    assert report["ambiguous_reference_ids"] == [2]
    assert report["eligible_reference_ids"] == [0, 1, 3]
