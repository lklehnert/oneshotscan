"""Classical two-direction trace evidence, without learned object recognition."""

from dataclasses import replace

import cv2
import numpy as np

from oneshotscan.geometry import mesh_evidence
from oneshotscan.geometry.heuristic_evidence import PageEvidence
from oneshotscan.geometry.ribbon_geometry import StructuralTrace


def printed_photo():
    photo = np.full((380, 480, 3), [25, 70, 45], dtype=np.uint8)
    corners = np.array([[70, 40], [420, 40], [420, 340], [70, 340]], dtype=np.int32)
    cv2.fillConvexPoly(photo, corners, (240, 240, 240))

    for row in range(11):
        for column in range(21):
            x = 95 + column * 14
            y = 72 + row * 22
            cv2.putText(
                photo,
                "E",
                (x, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (35, 35, 35),
                1,
                cv2.LINE_8,
            )

    return photo


def test_rotated_trace_restores_exact_native_coordinates_and_axis():
    original = np.array([[120, 90], [120, 120], [120, 150]], dtype=float)
    rotated = np.column_stack((original[:, 1], 479 - original[:, 0]))
    trace = StructuralTrace(rotated, 0.8)
    transform = np.diag([1 / 480, 1 / 380, 1]).astype(np.float32)
    result = mesh_evidence._classify_trace(
        trace, transform, inverse_quarter_turn_width=480
    )
    np.testing.assert_allclose(result.xy, original, rtol=0, atol=0)
    assert result.kind == "paper-v"
    assert 0 < result.score <= trace.score


def test_duplicate_filter_keeps_highest_score_and_both_material_axes():
    horizontal = np.array([[10, 20], [30, 20], [50, 20]], dtype=float)
    vertical = horizontal[:, ::-1]
    traces, counts = mesh_evidence._distinct_traces(
        [
            StructuralTrace(horizontal, 0.7, kind="paper-u"),
            StructuralTrace(horizontal + 0.5, 0.9, kind="paper-u"),
            StructuralTrace(vertical, 0.8, kind="paper-v"),
        ],
        limit_per_axis=2,
    )
    assert counts == {"paper-u": 1, "paper-v": 1}
    assert len(traces) == 2
    np.testing.assert_array_equal(traces[0].xy, horizontal + 0.5)


def test_two_detector_passes_keep_native_frame_and_input_pixels(monkeypatch):
    photo = np.zeros((380, 480, 3), dtype=np.uint8)
    corners = np.array([[70, 40], [420, 40], [420, 340], [70, 340]], dtype=float)
    horizontal = np.array([[120, 120], [180, 120], [240, 120]], dtype=float)
    vertical = np.array([[180, 90], [180, 150], [180, 210]], dtype=float)
    rotated_vertical = np.column_stack((vertical[:, 1], 479 - vertical[:, 0]))
    evidence = PageEvidence(
        corners=corners,
        sides=tuple(np.array([corners[i], corners[(i + 1) % 4]]) for i in range(4)),
        contour=corners,
        mask=np.ones(photo.shape[:2], dtype=bool),
        traces=(StructuralTrace(horizontal, 0.9),),
        diagnostics={"fixture": True},
    )
    calls = []

    def detect(image, *, maximum_edge):
        calls.append((image.shape, maximum_edge))

        if len(calls) == 1:
            return evidence

        return replace(evidence, traces=(StructuralTrace(rotated_vertical, 0.8),))

    monkeypatch.setattr(mesh_evidence, "extract_page_evidence", detect)
    original = photo.copy()
    result = mesh_evidence.extract_mesh_evidence(photo, maximum_analysis_edge=600)
    assert calls == [((380, 480, 3), 600), ((480, 380, 3), 600)]
    np.testing.assert_array_equal(photo, original)
    assert result.diagnostics["trace_axes"] == {"paper-u": 1, "paper-v": 1}
    assert result.diagnostics["uses_learned_weights"] is False
    assert result.diagnostics["axis_assignment_is_heuristic"] is True
    np.testing.assert_array_equal(result.corners, evidence.corners)


def test_real_classical_detector_extracts_traces_from_an_unmarked_rgb_fixture():
    photo = printed_photo()
    original = photo.copy()
    evidence = mesh_evidence.extract_mesh_evidence(photo, maximum_analysis_edge=600)
    np.testing.assert_array_equal(photo, original)
    assert evidence.mask.shape == photo.shape[:2]
    assert len(evidence.traces) > 0
    assert set(trace.kind for trace in evidence.traces) <= {"paper-u", "paper-v"}
    assert evidence.diagnostics["uses_learned_weights"] is False
    assert evidence.diagnostics["trace_axes"]["paper-u"] > 0
