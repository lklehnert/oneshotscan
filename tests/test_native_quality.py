from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from oneshotscan.markers.quality import resize_prediction_frame


def test_prediction_frame_conversion_preserves_centers_vectors_fields_and_inputs():
    prediction = {
        "xy": np.array([[5.5, 7.5]]),
        "anchors_px": np.array([[5.5, 7.5]]),
        "neighbors_px": np.array([[[6.0, 4.0], [12.0, 8.0]]]),
        "pitch_field_px": np.tile(
            np.array([6.0, 4.0, 12.0, 8.0])[:, None, None], (1, 3, 3)
        ),
        "confidence": np.array([0.8]),
    }
    original = {key: value.copy() for key, value in prediction.items()}
    converted = resize_prediction_frame(prediction, (128, 192), (64, 64))

    np.testing.assert_allclose(converted["xy"], [[1.5, 3.5]])
    np.testing.assert_allclose(converted["anchors_px"], [[1.5, 3.5]])
    np.testing.assert_allclose(converted["neighbors_px"], [[[2, 2], [4, 4]]])
    np.testing.assert_allclose(converted["pitch_field_px"][:, 0, 0], [2, 2, 4, 4])
    assert converted["pitch_field_px"].shape == (4, 3, 3)

    restored = resize_prediction_frame(converted, (64, 64), (128, 192))

    for key, value in original.items():
        np.testing.assert_array_equal(prediction[key], value)
        np.testing.assert_allclose(restored[key], value)

    with pytest.raises(ValueError, match="four right/down"):
        resize_prediction_frame(
            {**prediction, "pitch_field_px": np.zeros((2, 3, 3))},
            (128, 192),
            (64, 64),
        )


@pytest.mark.parametrize("inference_input", ["native", "sample"])
@pytest.mark.parametrize("model_input_size", [512, 1200])
@pytest.mark.parametrize("centroid_mode", ["peaks", "components"])
def test_actual_quality_evaluator_receives_declared_pixels_and_normalizes_frame(
    tmp_path, monkeypatch, inference_input, model_input_size, centroid_mode
):
    pytest.importorskip("torch")

    import oneshotscan.markers.model as model_module
    import oneshotscan.markers.quality as quality
    from oneshotscan.data.io import load_sample, read_manifest, read_rgb, write_json
    from oneshotscan.geometry.grid import resize_points
    from oneshotscan.markers.marker_graph import MarkerGraphResult

    project = Path(__file__).resolve().parents[1]
    dataset = project / "data/uvdoc-coded-development-512"
    manifest = dataset / "manifest.json"
    checkpoint = (
        project
        / "artifacts/uvdoc-coded-photometric-6000/probability-clipped-calibrated.pt"
    )

    if not manifest.is_file() or not checkpoint.is_file():
        pytest.skip(
            "The actual UVDoc development captures and trained checkpoint are not installed"
        )

    entry = next(
        entry for entry in read_manifest(manifest) if entry["split"] == "validation"
    )
    shutil.copyfile(dataset / entry["path"], tmp_path / "capture.npz")
    annotation_root = tmp_path / "dense_annotations"
    annotation_root.mkdir()
    annotation_name = entry["id"] + ".npz"
    shutil.copyfile(
        dataset / "dense_annotations" / annotation_name,
        annotation_root / annotation_name,
    )
    subset = tmp_path / "manifest.json"
    write_json(
        subset,
        {"schema_version": 1, "samples": [{**entry, "path": "capture.npz"}]},
    )
    sample = load_sample(tmp_path / "capture.npz")
    native_path = dataset / "native/samples/uv" / (entry["id"] + ".png")
    native_image = read_rgb(native_path)
    received = {}
    original_loader = model_module.load_checkpoint

    def resolution_model_loader(path):
        trained, metadata = original_loader(path)
        # No model forward or optimizer runs in this coordinate-contract test.
        model = model_module.TinyGridDetector(
            replace(trained.config, image_size=model_input_size)
        )
        return model.eval(), metadata

    def predictor_spy(model, image):
        received["inference_pixels"] = image.copy()
        xy = model.config.spec.uv() * (np.asarray(image.shape[1::-1]) - 1)
        received["raw_xy"] = xy.copy()
        return {
            "xy": xy,
            "confidence": np.ones(model.config.spec.count),
            "neighbors_px": np.tile(
                [20.0, 0.0, 0.0, 20.0], (model.config.spec.count, 1)
            ),
        }

    def refinement_spy(marker_image, prediction, spec, rows, columns, **kwargs):
        received["graph_marker_pixels"] = marker_image.copy()
        received["centroid_mode"] = kwargs["centroid_mode"]
        received["graph_xy"] = prediction["xy"].copy()
        diagnostics = {
            "components": [],
            "reference_constraint_repair": {"enabled": False, "repaired_components": 0},
            "coded_reference_ids": [],
            "index_reference_verified": False,
            "boundary_verified_assigned_fraction": 0.0,
            "reference_source": "unverified numerical contract fixture",
        }
        with np.load(annotation_root / annotation_name, allow_pickle=False) as arrays:
            dense = arrays["xy"]

        graph = MarkerGraphResult(
            resize_points(sample.xy, sample.image.shape[:2], native_image.shape[:2]),
            np.ones(spec.count),
            resize_points(dense, sample.image.shape[:2], native_image.shape[:2]),
            np.ones((89, 61)),
            np.zeros((89, 61), dtype=bool),
            diagnostics,
        )
        return graph, np.array([[0.0, 0.0]]), np.ones(1)

    def skip_overlays(output, worst):
        return None

    monkeypatch.setattr(model_module, "load_checkpoint", resolution_model_loader)
    monkeypatch.setattr(model_module, "predict", predictor_spy)
    monkeypatch.setattr(quality, "refine_uv_prediction", refinement_spy)
    monkeypatch.setattr(quality, "_save_overlays", skip_overlays)
    report = quality.evaluate_uv_graph(
        checkpoint,
        subset,
        dataset / "native",
        tmp_path / "evaluation",
        inference_input=inference_input,
        centroid_mode=centroid_mode,
    )
    expected_input = native_image if inference_input == "native" else sample.image
    expected_xy = (
        resize_points(
            received["raw_xy"], native_image.shape[:2], sample.image.shape[:2]
        )
        if inference_input == "native"
        else received["raw_xy"]
    )

    np.testing.assert_array_equal(received["inference_pixels"], expected_input)
    np.testing.assert_array_equal(received["graph_marker_pixels"], native_image)
    np.testing.assert_allclose(received["graph_xy"], expected_xy)
    assert report["inference_input"] == inference_input
    assert report["centroid_mode"] == centroid_mode
    assert received["centroid_mode"] == centroid_mode
    assert report["captures_with_verified_reference"] == 0
    assert report["pixels_at_resolution"] == 512
    assert report["coordinate_frame_hw"] == [512, 512]
    assert report["model_input_resolution"] == model_input_size
    assert report["coarse_matched_localization"]["p95_px"] < 1e-6
    assert report["dense_matched_localization"]["p95_px"] < 1e-6

    with np.load(tmp_path / "evaluation" / (entry["id"] + ".npz")) as arrays:
        np.testing.assert_allclose(arrays["xy"], sample.xy, atol=1e-6)
        assert arrays["centroid_mode"].item() == centroid_mode

    saved = json.loads((tmp_path / "evaluation/metrics.json").read_text())
    assert (
        saved["per_sample"][0]["native_marker_sha256"]
        == hashlib.sha256(native_path.read_bytes()).hexdigest()
    )
