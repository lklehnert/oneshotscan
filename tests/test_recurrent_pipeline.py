import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oneshotscan.geometry.recurrent import (
    RecurrentBackwardNet,
    RecurrentMapConfig,
    save_recurrent_checkpoint,
)
from oneshotscan.pipeline.scanner import GeometryScanner, ModelAssets


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["recurrent", "unet", "unet-forward"])
def recurrent_scan(monkeypatch, tmp_path, request):
    import oneshotscan.pipeline.scanner as scanner

    assets = ModelAssets.from_directory(tmp_path / "models")
    assets.boundary.parent.mkdir()

    for name in ("boundary", "aspect", "roi"):
        getattr(assets, name).write_bytes(b"unit-test installation fixture")

    metadata = {"training_sources": ["doc3d", "uvdoc-raw"]}
    if request.param == "recurrent":
        config = RecurrentMapConfig(
            input_size=128, grid_rows=7, grid_cols=5, iterations=2
        )
        save_recurrent_checkpoint(assets.grid, RecurrentBackwardNet(config), metadata)
    else:
        from oneshotscan.geometry.dense_map import (
            DenseBackwardUNet,
            DenseForwardUNet,
            DenseMapConfig,
            save_dense_checkpoint,
        )

        config = DenseMapConfig(
            input_size=128, grid_rows=7, grid_cols=5, base_channels=16
        )
        model_type = (
            DenseForwardUNet if request.param == "unet-forward" else DenseBackwardUNet
        )
        save_dense_checkpoint(assets.grid, model_type(config), metadata)

    def load_fixture(path):
        return torch.nn.Identity(), metadata

    monkeypatch.setattr(scanner, "load_boundary_checkpoint", load_fixture)
    monkeypatch.setattr(scanner, "load_image_aspect_checkpoint", load_fixture)
    monkeypatch.setattr(scanner, "load_roi_checkpoint", load_fixture)
    photo = np.full((140, 100, 3), 0.7, dtype=np.float32)
    mask = np.zeros(photo.shape[:2], dtype=bool)
    mask[14:127, 12:89] = True
    boundary = {
        "mask": mask,
        "confidence": 0.95,
        "contour_xy": np.array([[12, 14], [88, 14], [88, 126], [12, 126]]),
        "corners_xy": np.array([[12, 14], [88, 14], [88, 126], [12, 126]]),
    }
    monkeypatch.setattr(scanner, "predict_boundary", lambda model, image: boundary)
    monkeypatch.setattr(
        scanner,
        "predict_image_aspect",
        lambda model, image, predicted_boundary: {"width_over_height": 76 / 112},
    )
    roi = {
        "heatmap": mask.astype(np.float32) * 0.5,
        "positive_floor": 1e-4,
        "outside_boundary": "zero",
        "inside_boundary": "strictly positive",
        "uses_aspect_prediction": False,
    }
    monkeypatch.setattr(
        scanner, "predict_roi", lambda model, image, predicted_boundary: roi
    )
    row, column = np.indices(photo.shape[:2])
    restoration = SimpleNamespace(
        result=SimpleNamespace(image=photo.copy(), valid=mask),
        backward=SimpleNamespace(xy=np.stack((column, row), axis=-1)),
    )
    monkeypatch.setattr(scanner, "rectify_rgb", lambda *arguments: restoration)
    pipeline = GeometryScanner(assets, grid_backend=request.param)
    return photo, pipeline, pipeline.scan(photo)


def test_recurrent_backend_retains_photo_only_contract_and_truthful_diagnostics(
    recurrent_scan,
):
    photo, pipeline, result = recurrent_scan
    diagnostics = result["diagnostics"]
    mapping = diagnostics["coordinate_mapping"]
    assert pipeline.grid_backend in {"recurrent", "unet", "unet-forward"}
    assert diagnostics["capture_inputs"] == ["ordinary unmarked RGB photo"]
    assert not diagnostics["ground_truth_used"]
    assert not diagnostics["camera_intrinsics_used"]
    assert not mapping["learned_roi_sampling_used"]
    assert not mapping["learned_rgb_output"]
    assert mapping["refinement_iterations"] == (
        2 if pipeline.grid_backend == "recurrent" else 0
    )
    assert mapping["rgb_encoder_evaluations"] == 1
    assert "coordinate_queries" not in diagnostics
    has_image_samples = pipeline.grid_backend == "unet-forward"
    assert ("image_query_xy" in result["grid"]) is has_image_samples
    assert ("predicted_paper_uv" in result["grid"]) is has_image_samples
    assert result["grid"]["xy"].shape == (7, 5, 2)
    assert result["rectified_roi"].shape == photo.shape[:2]
    assert np.all(result["rectified_roi"][result["boundary"]["mask"]] == 0.5)
    assert not np.any(result["rectified_roi"][~result["boundary"]["mask"]])


@pytest.mark.parametrize("has_samples", [False, True])
def test_geometry_examples_preserve_actual_coordinate_evidence(
    recurrent_scan, monkeypatch, tmp_path, has_samples
):
    module = load_script("evaluate_query_geometry")
    monkeypatch.setattr(module, "save_restoration", lambda *arguments: None)
    photo, _, result = recurrent_scan

    if has_samples:
        result["grid"]["image_query_xy"] = np.array([[20.5, 40.1], [55.3, 90.2]])
        result["grid"]["predicted_paper_uv"] = np.array([[0.1, 0.2], [0.6, 0.8]])
    else:
        result["grid"].pop("image_query_xy", None)
        result["grid"].pop("predicted_paper_uv", None)

    output = tmp_path / "example"
    module.save_geometry_example(output, photo, result)

    with np.load(output / "predictions.npz") as arrays:
        np.testing.assert_array_equal(arrays["grid_xy"], result["grid"]["xy"])
        np.testing.assert_array_equal(
            arrays["paper_lattice_uv"], result["grid"]["paper_lattice_uv"]
        )
        assert ("image_query_xy" in arrays) is has_samples
        assert ("predicted_paper_uv" in arrays) is has_samples

        if has_samples:
            np.testing.assert_array_equal(
                arrays["image_query_xy"], result["grid"]["image_query_xy"]
            )

    assert (output / "sampled-queries.png").is_file() is has_samples
    assert (output / "predicted-grid.png").is_file()
    assert (output / "roi-heatmap.png").is_file()


@pytest.mark.parametrize(
    "script", ["evaluate_query_geometry", "evaluate_photo_scanner"]
)
@pytest.mark.parametrize("backend", ["recurrent", "unet", "unet-forward"])
def test_evaluators_forward_recurrent_and_boundary_installation_overrides(
    script, tmp_path, monkeypatch, backend
):
    module = load_script(script)
    photo = np.full((32, 48, 3), 0.7, dtype=np.float32)
    row, column = np.meshgrid(
        np.linspace(3, 28, 7), np.linspace(4, 43, 5), indexing="ij"
    )
    annotation_xy = np.stack((column, row), axis=-1)
    xyz = np.concatenate((annotation_xy / 100, np.zeros((7, 5, 1))), axis=-1)
    calls = []

    class Pages:
        entries = [{"id": "intentional-rejection"}]
        samples = [{"xyz": xyz}]

        def __len__(self):
            return 1

        def composition(self, index, *, return_reference=False):
            values = (photo, np.ones(photo.shape[:2]), annotation_xy)
            return (*values, None) if return_reference else values

    class Scanner:
        def __init__(self, assets, *, device, grid_backend):
            calls.append((assets.boundary, assets.grid, device, grid_backend))
            self.hashes = {}
            self.geometry = SimpleNamespace(hashes={})
            self.lighting = SimpleNamespace(hashes={})

        def scan(self, image):
            assert image is photo
            raise ValueError("intentional upstream boundary rejection")

    if script == "evaluate_query_geometry":
        monkeypatch.setattr(module, "validation_pages", lambda *arguments: Pages())
        monkeypatch.setattr(module, "GeometryScanner", Scanner)
    else:
        monkeypatch.setattr(module, "RGBPages", lambda *arguments: Pages())
        monkeypatch.setattr(module, "PhotoScanner", Scanner)

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    boundary = tmp_path / "chosen-boundary.pt"
    grid = tmp_path / "chosen-grid.pt"
    settings = {"frame": "square-stress"} if script == "evaluate_query_geometry" else {}
    report = module.evaluate(
        manifest,
        tmp_path / "evaluation",
        **settings,
        boundary_checkpoint=boundary,
        grid_checkpoint=grid,
        grid_backend=backend,
    )
    assert calls == [(boundary, grid, "cpu", backend)]
    assert report["captures"] == report["rejected"] == 1
    assert report["accepted"] == 0
    assert report["protocol"]["grid_backend"] == backend
    assert report["protocol"]["camera_intrinsics_used"] is False
    assert report["all_capture_map_recall_3_source_px"] == 0
    assert report["map_error_source_px_all_captures"]["p95"] == pytest.approx(
        np.hypot(*photo.shape[:2])
    )
