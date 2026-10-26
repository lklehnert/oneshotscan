import json

import numpy as np
import pytest

from oneshotscan.cli import main, parser
from oneshotscan.markers.framing import (
    CANVAS_HW,
    framing_receipt,
    predict_marker_image,
)
from oneshotscan.markers.qualification import _paired_evidence
from oneshotscan.markers.uv_evaluation import _cached_graph


def test_canvas_preserves_pixels_and_translates_only_point_origins():
    image = np.random.default_rng(11).random((99, 81, 3), dtype=np.float32)
    original = image.copy()
    top, left = (CANVAS_HW[0] - 99) // 2, (CANVAS_HW[1] - 81) // 2
    neighbors = np.array([[[36.0, 1.0], [2.0, 40.0]]])
    points = np.array([[left + 20.25, top + 40.75]])
    returned = {
        "xy": points,
        "anchors_px": points.copy(),
        "neighbors_px": neighbors,
        "confidence": np.array([0.8]),
    }
    received = []

    def predictor(pixels):
        received.append(pixels)
        return returned

    result = predict_marker_image(predictor, image, input_frame="uvdoc-canvas")
    canvas = received[0]
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))

    assert canvas.shape == (*CANVAS_HW, 3)
    np.testing.assert_array_equal(canvas[top : top + 99, left : left + 81], image)
    np.testing.assert_array_equal(canvas[0, 0], np.median(border, axis=0))
    np.testing.assert_array_equal(result["xy"], [[20.25, 40.75]])
    np.testing.assert_array_equal(result["anchors_px"], result["xy"])
    np.testing.assert_array_equal(result["neighbors_px"], neighbors)
    np.testing.assert_array_equal(returned["xy"], points)
    np.testing.assert_array_equal(image, original)
    assert result is not returned


def test_native_default_and_full_canvas_preserve_exact_predictions():
    image = np.zeros((*CANVAS_HW, 3), dtype=np.float32)
    returned = {"xy": np.array([[1.25, 9.75]])}
    received = []

    def predictor(pixels):
        received.append(pixels)
        return returned

    assert predict_marker_image(predictor, image) is returned
    result = predict_marker_image(predictor, image, input_frame="uvdoc-canvas")

    assert received[0] is image

    for pixels in received:
        np.testing.assert_array_equal(pixels, image)

    np.testing.assert_array_equal(result["xy"], returned["xy"])


def test_canvas_rejects_unsupported_domains_before_inference():
    received = []

    def predictor(pixels):
        received.append(pixels)
        return {"xy": np.zeros((1, 2))}

    for shape in ((1921, 100, 3), (100, 1081, 3), (1, 30, 3)):
        with pytest.raises(ValueError, match="native-scale crop"):
            predict_marker_image(
                predictor, np.zeros(shape, np.float32), input_frame="uvdoc-canvas"
            )

    for topology in ("local-pitch", "dense-pitch"):
        with pytest.raises(ValueError, match="global coarse vectors"):
            predict_marker_image(
                predictor,
                np.zeros((32, 32, 3), np.float32),
                input_frame="uvdoc-canvas",
                topology_output=topology,
            )

    assert not received

    with pytest.raises(ValueError, match="does not translate dense fields"):
        predict_marker_image(
            lambda pixels: {"pitch_field_px": np.zeros((4, 8, 8))},
            np.zeros((32, 32, 3), np.float32),
            input_frame="uvdoc-canvas",
        )

    with pytest.raises(ValueError, match="shape"):
        predict_marker_image(
            lambda pixels: {"xy": np.zeros((2, 2, 2))},
            np.zeros((32, 32, 3), np.float32),
            input_frame="uvdoc-canvas",
        )

    with pytest.raises(ValueError, match="Input frame"):
        framing_receipt("unknown")


def test_cli_passes_explicit_input_frame_and_keeps_native_default(monkeypatch):
    received = {}

    def evaluate(*args, **kwargs):
        received.update(kwargs)
        return {}

    monkeypatch.setattr("oneshotscan.markers.quality.evaluate_uv_graph", evaluate)
    main(
        [
            "uvdoc-quality",
            "--checkpoint",
            "unused",
            "--manifest",
            "unused",
            "--raw",
            "unused",
            "--output",
            "unused",
            "--input-frame",
            "uvdoc-canvas",
        ]
    )

    assert received["input_frame"] == "uvdoc-canvas"
    arguments = parser().parse_args(
        [
            "infer-uvdoc",
            "--checkpoint",
            "unused",
            "--image",
            "unused",
            "--source",
            "unused",
            "--output",
            "unused",
        ]
    )
    assert arguments.input_frame == "native"
    assert framing_receipt("uvdoc-canvas")["canvas_hw"] == list(CANVAS_HW)
    assert not framing_receipt("uvdoc-canvas")["document_rgb_modified"]


def test_pair_rejects_different_framing_and_same_profile_with_changed_source(tmp_path):
    from test_qualification import paired_fixture

    manifest, caches, entries = paired_fixture(tmp_path)
    first, second = [json.loads((path / "metrics.json").read_text()) for path in caches]
    manifest_hash = first["summary"]["manifest_sha256"]
    first["summary"]["input_framing"] = framing_receipt("native")
    second["summary"]["input_framing"] = framing_receipt("uvdoc-canvas")

    with pytest.raises(ValueError, match="input framing provenance"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")

    first["summary"]["input_framing"] = framing_receipt("uvdoc-canvas")
    _paired_evidence(first, second, entries, manifest_hash, "validation")
    second["summary"]["input_framing"]["source_sha256"] = "changed"

    with pytest.raises(ValueError, match="input framing provenance"):
        _paired_evidence(first, second, entries, manifest_hash, "validation")


def test_cache_preserves_framing_and_historical_native_default():
    arrays = {
        "xy": np.zeros((4, 2)),
        "confidence": np.zeros(4),
        "dense_xy": np.zeros((3, 3, 2)),
        "dense_confidence": np.zeros((3, 3)),
        "dense_reference_verified": np.zeros((3, 3), dtype=bool),
    }
    historical = _cached_graph(arrays, (1920, 1080))
    current = _cached_graph(
        {**arrays, "input_frame": np.array("uvdoc-canvas")}, (1920, 1080)
    )

    assert historical.diagnostics["input_framing"]["input_frame"] == "native"
    assert current.diagnostics["input_framing"]["input_frame"] == "uvdoc-canvas"


def test_sample_resolution_cannot_silently_use_camera_padding(tmp_path):
    from oneshotscan.markers.quality import evaluate_uv_graph

    with pytest.raises(ValueError, match="requires native marker pixels"):
        evaluate_uv_graph(
            "unused",
            "unused",
            "unused",
            tmp_path / "must-not-exist",
            input_frame="uvdoc-canvas",
            inference_input="sample",
        )

    assert not (tmp_path / "must-not-exist").exists()
