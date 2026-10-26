import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from oneshotscan.cli import parser
from oneshotscan.pipeline.scanner import GeometryScanner, PhotoScanner


def test_scan_cli_requires_only_image_and_output_and_rejects_camera_inputs():
    arguments = parser().parse_args(
        ["scan", "--image", "photo.jpg", "--output", "result"]
    )
    assert arguments.image == "photo.jpg"
    assert arguments.output == "result"
    assert not hasattr(arguments, "intrinsics")

    with pytest.raises(SystemExit):
        parser().parse_args(
            [
                "scan",
                "--image",
                "photo.jpg",
                "--output",
                "result",
                "--intrinsics",
                "camera.json",
            ]
        )

    assert list(inspect.signature(GeometryScanner.scan).parameters) == ["self", "photo"]
    assert list(inspect.signature(PhotoScanner.scan).parameters) == ["self", "photo"]


def test_geometry_uses_photo_only_and_aspect_never_receives_roi(monkeypatch):
    import oneshotscan.pipeline.scanner as module

    photo = np.full((60, 80, 3), 0.7, dtype=np.float32)
    mask = np.ones(photo.shape[:2], dtype=bool)
    boundary = {"mask": mask, "confidence": 0.9}
    roi = {
        "heatmap": np.full(mask.shape, 0.4, dtype=np.float32),
        "positive_floor": 1e-4,
        "outside_boundary": "exactly zero",
        "inside_boundary": "strictly positive",
        "uses_aspect_prediction": False,
    }
    calls = []

    def predict_boundary(model, image):
        calls.append("boundary")
        np.testing.assert_array_equal(image, photo)
        return boundary

    def predict_roi(model, image, received_boundary):
        calls.append("roi")
        np.testing.assert_array_equal(image, photo)
        assert received_boundary is boundary
        return roi

    def predict_aspect(model, image, received_boundary):
        calls.append("aspect")
        np.testing.assert_array_equal(image, photo)
        assert received_boundary is boundary
        return {"width_over_height": 1.5, "camera_intrinsics_used": False}

    class GridSpy:
        def predict(self, image, received_boundary, *, roi_prediction):
            calls.append("grid")
            np.testing.assert_array_equal(image, photo)
            assert received_boundary is boundary
            assert roi_prediction is roi
            return {
                "xy": np.zeros((9, 7, 2)),
                "shape_canonical": np.zeros((9, 7, 3)),
                "diagnostics": {"query_direction": "IMAGE xy to PAPER uv"},
            }

    def rectify(image, received_boundary, grid, aspect):
        calls.append("warp")
        np.testing.assert_array_equal(image, photo)
        assert received_boundary is boundary
        assert aspect == 1.5
        valid = np.ones((16, 24), dtype=bool)
        valid[0] = False
        return SimpleNamespace(
            result=SimpleNamespace(valid=valid),
            backward=SimpleNamespace(xy=np.full((16, 24, 2), 12, dtype=np.float32)),
        )

    monkeypatch.setattr(module, "predict_boundary", predict_boundary)
    monkeypatch.setattr(module, "predict_roi", predict_roi)
    monkeypatch.setattr(module, "predict_image_aspect", predict_aspect)
    monkeypatch.setattr(module, "rectify_rgb", rectify)
    scanner = GeometryScanner.__new__(GeometryScanner)
    scanner.boundary = "boundary-model"
    scanner.roi = "roi-model"
    scanner.aspect = "image-aspect-model"
    scanner.grid = GridSpy()
    scanner.grid_backend = "forward"
    scanner.device = "cpu"
    scanner.hashes = {"purpose": "call-contract fixture"}
    result = scanner.scan(photo)
    assert calls == ["boundary", "roi", "aspect", "grid", "warp"]
    assert result["diagnostics"]["capture_inputs"] == ["ordinary unmarked RGB photo"]
    assert not result["diagnostics"]["camera_intrinsics_used"]
    assert not result["diagnostics"]["camera_intrinsics_predicted"]
    assert (result["rectified_roi"][0] == 0).all()
    assert (result["rectified_roi"][1:] > 0).all()
    assert result["diagnostics"]["coordinate_queries"] is result["grid"]["diagnostics"]


def test_complete_pipeline_passes_original_photo_and_roi_to_lighting():
    photo = np.full((60, 80, 3), 0.7, dtype=np.float32)
    scan_rgb = np.full((16, 24, 3), 0.6, dtype=np.float32)
    valid = np.ones((16, 24), dtype=bool)
    heatmap = np.full(valid.shape, 0.4, dtype=np.float32)
    grid = {"shape_canonical": np.zeros((9, 7, 3))}

    class Geometry:
        hashes = {"geometry": "fixture"}

        def scan(self, image):
            assert image is photo
            return {
                "restoration": SimpleNamespace(
                    result=SimpleNamespace(image=scan_rgb, valid=valid)
                ),
                "rectified_roi": heatmap,
                "grid": grid,
                "diagnostics": {"timing_ms": {}},
            }

    class Lighting:
        hashes = {"lighting": "fixture"}

        def correct(self, original, scan, present, geometry, roi):
            assert original is photo
            assert scan is scan_rgb
            assert present is valid
            assert geometry is grid
            assert roi is heatmap
            return SimpleNamespace(
                image=scan_rgb, diagnostics={"total_ms": 1}
            ), np.zeros((3, 9))

    scanner = PhotoScanner.__new__(PhotoScanner)
    scanner.geometry = Geometry()
    scanner.lighting = Lighting()
    result = scanner.scan(photo)
    assert result["diagnostics"]["illumination_stages_applied"]
    assert result["corrected"] is scan_rgb

    with pytest.raises(TypeError):
        scanner.scan(photo, np.eye(3))


def test_scan_saver_preserves_actual_model_queries_and_population_metadata(
    tmp_path, monkeypatch
):
    import json

    from oneshotscan.pipeline import restoration
    from oneshotscan.pipeline.scanner import save_scan
    from oneshotscan.lighting import illumination_shadow_inference

    def save_restoration(directory, result):
        directory.mkdir()

    def save_correction(directory, result):
        directory.mkdir()

    monkeypatch.setattr(restoration, "save_restoration", save_restoration)
    monkeypatch.setattr(
        illumination_shadow_inference, "save_shadow_correction", save_correction
    )
    queries = np.array([[5.25, 8.3], [21.9, 31.1], [4.0, 20.0]], np.float32)
    paper_uv = np.array([[0.1, 0.2], [0.7, 0.8], [0.0, 0.5]], np.float32)
    sampling = {
        "query_direction": "IMAGE xy to PAPER uv",
        "interior_queries": 2,
        "boundary_queries": 1,
        "uniform_sampling_fraction": 0.25,
        "roi_sampling_fraction": 0.75,
        "sampling_seed": 131,
    }
    result = {
        "restoration": object(),
        "illumination": object(),
        "boundary": {
            "contour_xy": np.array([[4, 4], [40, 4], [40, 40], [4, 40]]),
            "corners_xy": np.array([[4, 4], [40, 4], [40, 40], [4, 40]]),
        },
        "grid": {
            "xy": np.zeros((9, 7, 2)),
            "shape_canonical": np.zeros((9, 7, 3)),
            "image_query_xy": queries,
            "predicted_paper_uv": paper_uv,
            "diagnostics": sampling,
        },
        "roi": {"heatmap": np.ones((48, 48))},
        "rectified_roi": np.ones((16, 24)),
        "lighting_coefficients_rgb": np.zeros((3, 9)),
        "diagnostics": {"coordinate_queries": sampling},
    }
    directory = tmp_path / "scan"
    save_scan(directory, result)

    with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["image_query_xy"], queries)
        np.testing.assert_array_equal(saved["predicted_paper_uv"], paper_uv)
        assert saved["grid_xy"].shape == (9, 7, 2)
        assert saved["image_query_xy"].shape == (3, 2)

    assert json.loads((directory / "sampling.json").read_text()) == sampling
    diagnostics = json.loads((directory / "scan.json").read_text())
    assert diagnostics["coordinate_queries"] == sampling

    with pytest.raises(FileExistsError):
        save_scan(directory, result)
