from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.cli import main, parser
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.macro_directions import MACRO_COLUMNS, MACRO_ROWS
from oneshotscan.markers.quality import refine_uv_prediction
from oneshotscan.markers.uv_evaluation import _cached_graph


def prediction():
    row, column = np.meshgrid(MACRO_ROWS, MACRO_COLUMNS, indexing="ij")
    xy = np.stack((24 + 8 * column, 24 + 8 * row), axis=-1)
    return {
        "xy": xy.reshape(63, 2).astype(float),
        "confidence": np.ones(63),
        "neighbors_px": np.tile([[72.0, 0.0], [0.0, 80.0]], (63, 1, 1)),
        "neighbor_semantics": "global",
    }


def refine(image, values, **kwargs):
    return refine_uv_prediction(
        image,
        values,
        GridSpec(9, 7),
        MACRO_ROWS,
        MACRO_COLUMNS,
        prediction_hw=image.shape[:2],
        reference_mode="coded",
        centroid_mode="components",
        direction_mode="macro-tps",
        **kwargs,
    )


def test_measured_field_and_full_coarse_interval_units_reach_graph(monkeypatch):
    received = {}
    markers = np.array([[120.0, 160.0], [128.0, 160.0]])
    measured = np.tile([[0.0, 8.0], [8.0, 0.0]], (2, 1, 1))
    expected = prediction()

    def macro_spy(image, detected, coarse_xy, confidence, coarse_vectors):
        received["coarse_vectors"] = coarse_vectors.copy()
        np.testing.assert_array_equal(detected, markers)
        np.testing.assert_array_equal(coarse_xy, expected["xy"])
        return measured, {"hypotheses_are_reference_proofs": False}

    def graph_spy(*args, **kwargs):
        received.update(kwargs)
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr(
        "oneshotscan.markers.quality.observed_macro_directions", macro_spy
    )
    monkeypatch.setattr("oneshotscan.markers.quality.match_marker_grid", graph_spy)
    monkeypatch.setattr(
        "oneshotscan.markers.quality.detect_uv_centroids",
        lambda image, pitch, *, mode: (markers, np.ones(2)),
    )
    graph, _, _ = refine(
        np.zeros((760, 540, 3), dtype=np.float32),
        expected,
        constrain_references=True,
    )

    np.testing.assert_array_equal(
        received["coarse_vectors"], expected["neighbors_px"].reshape(63, 4)
    )
    assert received["marker_directions_px"] is measured
    assert not received["refine_spacing"]
    assert received["constrain_references"]
    assert received["coded_anchors"] == []
    assert graph.diagnostics["direction_mode"] == "macro-tps"
    assert not graph.diagnostics["macro_direction_profile"][
        "hypotheses_are_reference_proofs"
    ]


@pytest.mark.parametrize("semantics", ["local-pitch", "dense-pitch"])
def test_per_dot_vectors_are_rejected_before_use(semantics):
    values = {**prediction(), "neighbor_semantics": semantics}

    with pytest.raises(ValueError, match="global coarse-interval vectors"):
        refine(np.zeros((760, 540, 3), dtype=np.float32), values)


def test_perfect_macro_axes_cannot_replace_missing_coded_references(monkeypatch):
    row, column = np.meshgrid(np.arange(89), np.arange(61), indexing="ij")
    markers = np.stack((24 + 8 * column, 24 + 8 * row), axis=-1)
    markers = markers.reshape(-1, 2).astype(float)
    directions = np.tile([[0.0, 8.0], [8.0, 0.0]], (len(markers), 1, 1))
    monkeypatch.setattr(
        "oneshotscan.markers.quality.detect_uv_centroids",
        lambda image, pitch, *, mode: (markers, np.ones(len(markers))),
    )
    monkeypatch.setattr(
        "oneshotscan.markers.quality.observed_macro_directions",
        lambda *args: (directions, {"hypotheses_are_reference_proofs": False}),
    )
    graph, _, _ = refine(
        np.zeros((760, 540, 3), dtype=np.float32),
        prediction(),
        constrain_references=True,
    )

    assert not graph.dense_reference_verified.any()
    assert not graph.diagnostics["index_reference_verified"]


def test_cli_profile_reaches_evaluator(monkeypatch):
    received = {}

    def evaluator_spy(*args, **kwargs):
        received.update(kwargs)
        return {}

    monkeypatch.setattr("oneshotscan.markers.quality.evaluate_uv_graph", evaluator_spy)
    main(
        [
            "uvdoc-quality",
            "--checkpoint",
            "unused.pt",
            "--manifest",
            "unused.json",
            "--raw",
            "unused",
            "--output",
            "unused",
            "--reference-mode",
            "coded",
            "--centroid-mode",
            "components",
            "--direction-mode",
            "macro-tps",
        ]
    )

    assert received["direction_mode"] == "macro-tps"
    arguments = parser().parse_args(
        [
            "infer-uvdoc",
            "--checkpoint",
            "unused.pt",
            "--image",
            "unused.png",
            "--source",
            "unused.png",
            "--output",
            "unused",
            "--direction-mode",
            "macro-tps",
        ]
    )
    assert arguments.direction_mode == "macro-tps"


def test_cache_preserves_profile_and_historical_default():
    arrays = {
        "xy": np.zeros((4, 2)),
        "confidence": np.zeros(4),
        "dense_xy": np.zeros((3, 3, 2)),
        "dense_confidence": np.zeros((3, 3)),
        "dense_reference_verified": np.zeros((3, 3), dtype=bool),
    }
    historical = _cached_graph(arrays, (1920, 1080))
    current = _cached_graph(
        {**arrays, "direction_mode": np.array("macro-tps")}, (1920, 1080)
    )

    assert historical.diagnostics["direction_mode"] == "neural"
    assert current.diagnostics["direction_mode"] == "macro-tps"
