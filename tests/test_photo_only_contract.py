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
            return {"xy": np.zeros((9, 7, 2)), "shape_canonical": np.zeros((9, 7, 3))}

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
