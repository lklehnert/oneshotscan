from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from oneshotscan.cli import main, parser
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.markers.marker_graph import (
    _contrast_component_centroids,
    detect_uv_centroids,
)
from oneshotscan.markers.quality import refine_uv_prediction
from oneshotscan.markers.uv_evaluation import _cached_graph


def marker_image():
    image = np.empty((160, 160, 3), dtype=np.float32)
    image[:] = [0.02, 0.2, 0.8]
    y, x = np.mgrid[:160, :160]
    fine = np.array([46.3, 80.6])
    image[:, :, 1] += 0.35 * np.exp(
        -((x - fine[0]) ** 2 + (y - fine[1]) ** 2) / (2 * 1.1**2)
    )
    cv2.rectangle(image, (74, 75), (86, 87), (0.1, 0.7, 0.95), -1)
    return image, np.array([fine, [80.0, 81.0]])


def test_components_center_flat_anchors_and_preserve_fine_subpixel_dots():
    image, truth = marker_image()
    original = image.copy()
    component_xy, strength = detect_uv_centroids(image, 32, mode="components")
    peak_xy, _ = detect_uv_centroids(image, 32, mode="peaks")
    distances = cKDTree(component_xy).query(truth)[0]

    assert len(component_xy) == 2
    assert np.max(distances) < 0.2
    assert np.isfinite(strength).all() and (strength > 0).all()
    assert cKDTree(peak_xy).query(truth[1])[0] > 1
    np.testing.assert_array_equal(image, original)


def test_components_reject_weak_responses_and_merged_glare():
    contrast = np.zeros((80, 100), dtype=np.float32)
    contrast[10:14, 10:14] = 0.2
    contrast[25:28, 10:13] = 0.007
    contrast[40:44, 10:60] = 0.2
    xy, strength = _contrast_component_centroids(
        contrast, np.ones_like(contrast, dtype=bool), 0.01, 16
    )

    np.testing.assert_allclose(xy, [[11.5, 11.5]])
    np.testing.assert_allclose(strength, [0.2])


def test_default_mode_is_bit_identical_and_blank_inputs_remain_empty():
    image, _ = marker_image()

    for actual, expected in zip(
        detect_uv_centroids(image, 32),
        detect_uv_centroids(image, 32, mode="peaks"),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)

    for mode in ("peaks", "components"):
        xy, strength = detect_uv_centroids(np.zeros_like(image), 32, mode=mode)

        assert xy.shape == (0, 2)
        assert strength.shape == (0,)

    with pytest.raises(ValueError, match="Centroid mode"):
        detect_uv_centroids(image, 32, mode="unknown")


def test_refinement_passes_selected_centroids_without_changing_reference_guards(
    monkeypatch,
):
    image, _ = marker_image()
    seen = {}

    def centroid_spy(image, pitch, *, mode):
        seen["mode"] = mode
        return np.empty((0, 2)), np.empty(0)

    def graph_spy(*args, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(diagnostics={})

    monkeypatch.setattr("oneshotscan.markers.quality.detect_uv_centroids", centroid_spy)
    monkeypatch.setattr("oneshotscan.markers.quality.match_marker_grid", graph_spy)
    prediction = {
        "xy": np.array([[20, 20], [140, 20], [20, 140], [140, 140]], dtype=float),
        "neighbors_px": np.tile([640, 0, 0, 640], (4, 1)),
    }
    graph, _, _ = refine_uv_prediction(
        image,
        prediction,
        GridSpec(2, 2),
        np.array([4, 84]),
        np.array([3, 57]),
        prediction_hw=(160, 160),
        reference_mode="coded",
        constrain_references=True,
        centroid_mode="components",
    )

    assert seen["mode"] == "components"
    assert seen["constrain_references"]
    assert seen["coded_anchors"] == []
    assert graph.diagnostics["centroid_mode"] == "components"


def test_quality_cli_passes_explicit_decoder_profile(monkeypatch):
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
            "--centroid-mode",
            "components",
        ]
    )

    assert received["centroid_mode"] == "components"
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
            "--centroid-mode",
            "components",
        ]
    )

    assert arguments.centroid_mode == "components"


def test_cached_graph_preserves_profile_and_defaults_historical_caches_to_peaks():
    arrays = {
        "xy": np.zeros((4, 2)),
        "confidence": np.zeros(4),
        "dense_xy": np.zeros((3, 3, 2)),
        "dense_confidence": np.zeros((3, 3)),
        "dense_reference_verified": np.zeros((3, 3), dtype=bool),
    }
    historical = _cached_graph(arrays, (1920, 1080))
    current = _cached_graph(
        {**arrays, "centroid_mode": np.array("components")}, (1920, 1080)
    )

    assert historical.diagnostics["centroid_mode"] == "peaks"
    assert current.diagnostics["centroid_mode"] == "components"
