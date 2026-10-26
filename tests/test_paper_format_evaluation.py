import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


PROJECT = Path(__file__).resolve().parents[1]


def evaluator_module():
    path = PROJECT / "scripts/evaluate_paper_formats.py"
    specification = importlib.util.spec_from_file_location("format_evaluation", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def install_fixture(monkeypatch, module):
    row, column = np.meshgrid(
        np.linspace(-0.7, 0.7, 13), np.linspace(-0.5, 0.5, 9), indexing="ij"
    )
    mesh = np.stack((column, row, 0.05 * np.abs(column)), axis=-1)
    visible = np.zeros((60, 80), dtype=bool)
    visible[15:45, 20:60] = True
    pages = SimpleNamespace(
        entries=[{"geometry_id": "uvdoc-validation-geometry"}],
        samples=[
            {
                "blank": np.full((60, 80, 3), 100, dtype=np.uint8),
                "visible": visible,
            }
        ],
        texture_pixels=[np.full((24, 18, 3), 0.9, dtype=np.float32)],
    )
    received = []

    class Aspect(torch.nn.Module):
        config = SimpleNamespace(profile="boundary")

        def forward(self, features):
            return torch.zeros(features.shape[0], device=features.device)

    class Scanner:
        def __init__(self, assets, *, device):
            pages.selected_assets = assets
            self.geometry = SimpleNamespace(hashes={}, aspect=Aspect())
            self.lighting = SimpleNamespace(hashes={})

        def scan(self, photo, intrinsics):
            received.append((photo.copy(), intrinsics.copy()))
            return {
                "aspect": {"width_over_height": 0.7},
                "boundary": {"mask": np.ones(photo.shape[:2], dtype=bool)},
                "restoration": SimpleNamespace(
                    result=SimpleNamespace(valid=np.ones((70, 49), dtype=bool))
                ),
            }

    def save_scan(path, result):
        assert not path.exists()
        assert isinstance(result, dict)
        path.mkdir()

    monkeypatch.setattr(module, "VALIDATION_INDICES", (0,))
    monkeypatch.setattr(module, "FORMAT_DIMENSIONS", {"US-Legal": (8.5, 14)})
    monkeypatch.setattr(module, "RGBPages", lambda *args: pages)
    monkeypatch.setattr(module, "prepare_meshes", lambda *args: ([mesh], pages.entries))
    monkeypatch.setattr(module, "PhotoScanner", Scanner)
    monkeypatch.setattr(module, "save_scan", save_scan)
    return pages, mesh, received


def test_evaluator_unpacks_meshes_and_saves_dictionary_results_in_fresh_child(
    tmp_path, monkeypatch
):
    module = evaluator_module()
    _, _, received = install_fixture(monkeypatch, module)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    output = tmp_path / "evaluation"
    summary = module.evaluate(manifest, output)

    assert len(received) == 2
    assert all(photo.shape == (320, 320, 3) for photo, _ in received)
    assert all(camera.shape == (3, 3) for _, camera in received)
    assert summary["portrait"]["accepted"] == 1
    assert summary["landscape"]["accepted"] == 1
    assert len(list((output / "examples").glob("*/scan"))) == 2
    assert (output / "report.json").is_file()


def test_mismatched_geometry_order_fails_before_creating_output(tmp_path, monkeypatch):
    module = evaluator_module()
    _, mesh, received = install_fixture(monkeypatch, module)
    monkeypatch.setattr(
        module,
        "prepare_meshes",
        lambda *args: ([mesh], [{"geometry_id": "different-geometry"}]),
    )
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="same geometry order"):
        module.evaluate(tmp_path / "absent-manifest.json", output)

    assert not output.exists()
    assert not received


def test_candidate_grid_is_installation_configuration_only(tmp_path, monkeypatch):
    module = evaluator_module()
    pages, _, received = install_fixture(monkeypatch, module)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    checkpoint = tmp_path / "candidate-grid.pt"

    module.evaluate(manifest, tmp_path / "candidate", grid_checkpoint=checkpoint)

    assert pages.selected_assets.grid == checkpoint
    assert pages.selected_assets.aspect == module.ScanModelAssets().aspect
    assert pages.selected_assets.correction.name == "best.pt"
    assert len(received) == 2
    assert all(len(item) == 2 for item in received)
