"""Classical contour and two-direction content evidence for an isometric sheet."""

from dataclasses import replace

import cv2
import numpy as np

from oneshotscan.geometry.heuristic_evidence import extract_page_evidence
from oneshotscan.geometry.ribbon_geometry import StructuralTrace


def _classify_trace(trace, transform, *, inverse_quarter_turn_width=None):
    xy = np.asarray(trace.xy, dtype=np.float64)

    if inverse_quarter_turn_width is not None:
        xy = np.stack((inverse_quarter_turn_width - 1 - xy[:, 1], xy[:, 0]), axis=-1)

    uv = cv2.perspectiveTransform(xy[None].astype(np.float32), transform)[0]
    extent = np.ptp(uv, axis=0)
    direction = int(np.argmax(extent))
    along = float(extent[direction])
    across = float(extent[1 - direction])

    if along < 0.10 or across > 0.4 * along:
        return None

    coherence = np.exp(-4 * float(uv[:, 1 - direction].std()) / max(along, 1e-6))
    score = float(trace.score * coherence)
    return StructuralTrace(xy, score, kind="paper-u" if direction == 0 else "paper-v")


def _distinct_traces(candidates, limit_per_axis):
    selected = []
    counts = {"paper-u": 0, "paper-v": 0}

    for trace in sorted(candidates, key=lambda item: -item.score):
        if counts[trace.kind] >= limit_per_axis:
            continue

        duplicate = False

        for existing in selected:
            if existing.kind != trace.kind:
                continue

            distances = np.linalg.norm(trace.xy[:, None] - existing.xy[None], axis=-1)
            close_fraction = float((distances.min(axis=1) < 3).mean())
            reciprocal_fraction = float((distances.min(axis=0) < 3).mean())

            if min(close_fraction, reciprocal_fraction) > 0.65:
                duplicate = True
                break

        if duplicate:
            continue

        selected.append(trace)
        counts[trace.kind] += 1

    return tuple(selected), counts


def extract_mesh_evidence(image, *, maximum_analysis_edge=1200, limit_per_axis=24):
    if type(limit_per_axis) is not int or not 1 <= limit_per_axis <= 48:
        raise ValueError("The trace limit must be an integer between 1 and 48")

    original = extract_page_evidence(image, maximum_edge=maximum_analysis_edge)
    turned = extract_page_evidence(
        np.rot90(image).copy(), maximum_edge=maximum_analysis_edge
    )
    rectangle = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(
        original.corners.astype(np.float32), rectangle
    )
    candidates = []

    for trace in original.traces:
        candidate = _classify_trace(trace, transform)

        if candidate is not None:
            candidates.append(candidate)

    for trace in turned.traces:
        candidate = _classify_trace(
            trace, transform, inverse_quarter_turn_width=image.shape[1]
        )

        if candidate is not None:
            candidates.append(candidate)

    traces, counts = _distinct_traces(candidates, limit_per_axis)
    metadata = {
        **original.diagnostics,
        "trace_detector": "two quarter-turn passes of classical connected-component graphs",
        "trace_axis_assignment": "dominant extent in the initial projective rectangle",
        "trace_candidates_after_axis_filter": len(candidates),
        "trace_axes": counts,
        "traces": len(traces),
        "uses_learned_weights": False,
        "axis_assignment_is_heuristic": True,
    }
    return replace(original, traces=traces, diagnostics=metadata)
