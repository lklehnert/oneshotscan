import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.rgb_grid import RGBGridPredictor, UPSTREAM_INPUT_HW


PROJECT = Path(__file__).resolve().parents[1]


def comparison_module():
    path = PROJECT / "scripts/compare_rgb_grid_reference.py"
    specification = importlib.util.spec_from_file_location("grid_reference", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_scoring_requires_hwc_and_interpolates_both_nominal_orientations():
    module = comparison_module()

    for height, width in ((89, 61), (61, 89)):
        row, column = np.meshgrid(
            np.linspace(20, 290, height), np.linspace(10, 230, width), indexing="ij"
        )
        truth = np.stack((column, row), axis=-1)
        actual = module.resize_grid(truth)
        output_y, output_x = np.meshgrid(
            np.linspace(20, 290, 45), np.linspace(10, 230, 31), indexing="ij"
        )
        expected = np.stack((output_x, output_y), axis=-1)
        np.testing.assert_allclose(actual, expected, atol=4e-5)
        metrics = module.distribution(np.linalg.norm(actual - expected, axis=-1))

        assert metrics["p95"] < 4e-5
        assert metrics["recall_3px"] == 1

        with pytest.raises(ValueError, match="HxWx2"):
            module.resize_grid(truth.transpose(2, 0, 1))

    with pytest.raises(ValueError, match="finite"):
        module.resize_grid(np.full((3, 4, 2), np.nan))


def test_all_grid_models_receive_only_shared_predicted_front_end(monkeypatch):
    module = comparison_module()
    photo = np.full((80, 120, 3), 0.6, dtype=np.float32)
    camera = np.array([[150, 0, 60], [0, 160, 40], [0, 0, 1]], dtype=float)
    predicted_boundary = {"mask": np.ones((80, 120), dtype=bool)}
    calls = []

    def boundary(model, received):
        assert model == "boundary-model" and received is photo
        return predicted_boundary

    def aspect(model, received, intrinsics):
        assert model == "aspect-model" and received is predicted_boundary
        assert intrinsics is camera
        return {"width_over_height": 1.4}

    class GridSpy:
        def predict(self, image, boundary, ratio):
            calls.append((image, boundary, ratio))
            return {"xy": np.zeros((45, 31, 2))}

    class Rejected:
        def predict(self, image, boundary, ratio):
            raise ValueError("explicit predicted-grid rejection")

    monkeypatch.setattr(module, "predict_boundary", boundary)
    monkeypatch.setattr(module, "predict_aspect", aspect)
    grids, timings, failures, ratio = module.infer_grids(
        photo,
        camera,
        "boundary-model",
        "aspect-model",
        {"first": GridSpy(), "second": GridSpy(), "rejected": Rejected()},
        device="cpu",
    )

    assert all(
        image is photo and item is predicted_boundary and value == 1.4
        for image, item, value in calls
    )
    assert set(grids) == {"first", "second"}
    assert set(timings) == {"first", "second", "rejected"}
    assert failures == {"rejected": "explicit predicted-grid rejection"}
    assert ratio == {"width_over_height": 1.4}
    assert all(value >= 0 for value in timings.values())


@pytest.mark.parametrize("ratio", [0.7, 1.4])
def test_published_normalized_grid_returns_native_xy_after_orientation(ratio):
    received = []

    class NormalizedPlane(torch.nn.Module):
        def forward(self, tensor):
            received.append(tensor.detach().numpy())
            row, column = torch.meshgrid(
                torch.linspace(-1, 1, 5), torch.linspace(-1, 1, 3), indexing="ij"
            )
            grid = torch.stack((column, row))[None]
            return grid, torch.zeros((1, 3, 5, 3))

    predictor = RGBGridPredictor.__new__(RGBGridPredictor)
    predictor.model = NormalizedPlane()
    predictor.device = torch.device("cpu")
    predictor.checkpoint_sha256 = "unit-coordinate-contract"
    photo = np.full((80, 120, 3), 0.5, dtype=np.float32)
    boundary = {"mask": np.ones((80, 120), dtype=bool)}
    prediction = predictor.predict(photo, boundary, ratio)
    grid = prediction["xy"]
    corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]

    np.testing.assert_allclose(
        corners, [[0, 0], [119, 0], [119, 79], [0, 79]], atol=1e-5
    )
    assert received[0].shape == (1, 3, *UPSTREAM_INPUT_HW)
    assert grid.shape == ((3, 5, 2) if ratio > 1 else (5, 3, 2))
    assert prediction["crop_xyxy"] == [0, 0, 120, 80]
    assert prediction["landscape"] == (ratio > 1)
