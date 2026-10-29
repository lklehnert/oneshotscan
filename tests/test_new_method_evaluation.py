"""Fixed-protocol scoring, failures and recovery for the fresh learned methods."""

import json

import numpy as np
import pytest

from oneshotscan.evaluation import new_method_geometry
from oneshotscan.evaluation.photo_geometry import METRIC_HW, unit_lattice
from oneshotscan.pipeline.geometry_result import render_geometry_prediction


def fixture_geometry():
    material = unit_lattice((9, 7))
    grid = material * [80, 100] + [20, 10]
    xyz = np.dstack((material * [80, 100], np.zeros(material.shape[:2])))
    return grid, xyz


def fixture_photo():
    return (
        np.random.default_rng(573).uniform(0.1, 0.9, (128, 120, 3)).astype(np.float32)
    )


def fixture_result(photo, *, unsupported=False):
    grid, _ = fixture_geometry()

    if unsupported:
        grid[4, 3] = grid[6, 4]

    return render_geometry_prediction(
        photo,
        grid,
        0.8,
        diagnostics={"timing_ms": {"geometry_total": 1.0}},
        maximum_output_edge=512,
    )


def install_fixtures(monkeypatch, *, interrupt=False):
    grid, xyz = fixture_geometry()
    calls = []

    class Pages:
        entries = [{"id": f"capture-{index:03d}"} for index in range(126)]
        samples = [{"xyz": xyz} for _ in range(126)]

        def __init__(self, *arguments):
            pass

        def __len__(self):
            return len(self.entries)

    class Scanner:
        receipt = {"unit_test_fixture": True}
        model_hashes = {"fixture": "no-trained-model"}
        interrupted = False

        def __init__(self, checkpoint, *, device):
            assert device == "cpu"

        def scan(self, photo):
            calls.append(photo.shape)

            if photo[0, 0, 0] == 0:
                raise ValueError("Fixture: no complete page geometry")

            if interrupt and not Scanner.interrupted:
                Scanner.interrupted = True
                raise RuntimeError("Intentional evaluator interruption fixture")

            return fixture_result(photo, unsupported=True)

    def composition(pages, index, native_root, *, isotropic_augmentation):
        assert isotropic_augmentation is True
        photo = fixture_photo()
        photo[0, 0] = index / 126
        return photo, np.ones(photo.shape[:2]), grid, {"fixture_index": index}

    monkeypatch.setattr(new_method_geometry, "RGBPages", Pages)
    monkeypatch.setattr(
        new_method_geometry, "native_validation_composition", composition
    )
    monkeypatch.setitem(new_method_geometry.METHODS, "geometry-flow", Scanner)
    return calls


def test_gallery_retains_exact_samples_and_raw_illumination(tmp_path):
    photo = fixture_photo()
    result = fixture_result(photo)
    output = tmp_path / "example"
    new_method_geometry.save_prediction(output, photo, result)
    backward = result["restoration"].backward

    with np.load(output / "geometry.npz", allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["backward_xy"], backward.xy)
        np.testing.assert_array_equal(payload["backward_valid"], backward.valid)
        np.testing.assert_array_equal(
            payload["illumination"], result["restoration"].illumination
        )
        assert int(payload["source_sample_counts"].sum()) == int(backward.valid.sum())

    metadata = json.loads((output / "diagnostics.json").read_text())
    assert metadata["sampling_display"]["uses_learned_heatmap"] is False
    assert (output / "scan.png").is_file()
    assert (output / "corrected.png").is_file()
    assert (output / "source-sampling-density.png").is_file()


def test_native_evaluator_keeps_rejection_and_unsupported_penalties(
    tmp_path, monkeypatch
):
    calls = install_fixtures(monkeypatch)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    output = tmp_path / "evaluation"
    report = new_method_geometry.evaluate_new_method(
        manifest,
        tmp_path,
        tmp_path / "fixture.pt",
        output,
        method="geometry-flow",
        only_ids=("capture-000", "capture-001"),
        save_ids=("capture-000", "capture-001"),
    )
    assert calls == [(128, 120, 3), (128, 120, 3)]
    assert report["captures"] == 2
    assert report["rejected"] == report["accepted"] == 1
    assert report["target"]["achieved"] is False
    assert report["all_source_replay_exact"] is True
    assert report["protocol"]["ground_truth_in_scanner_inputs"] is False
    diagonal = np.hypot(128, 120)
    assert report["map_error_source_px_all_captures"]["median"] == pytest.approx(
        diagonal
    )

    with np.load(output / "capture-errors/00001.npz", allow_pickle=False) as payload:
        assert payload["dense_source"].shape == (np.prod(METRIC_HW),)
        assert (payload["dense_source"] == diagonal).any()
        assert (payload["dense_source"] < 1).any()

    assert (output / "examples/capture-000/input.png").is_file()
    assert (output / "examples/capture-001/geometry.npz").is_file()

    with pytest.raises(FileExistsError, match="complete report"):
        new_method_geometry.evaluate_new_method(
            manifest,
            tmp_path,
            tmp_path / "fixture.pt",
            output,
            method="geometry-flow",
            only_ids=("capture-000", "capture-001"),
            save_ids=("capture-000", "capture-001"),
            resume=True,
        )


def test_interrupted_native_evaluation_recovers_without_replaying_committed_scan(
    tmp_path, monkeypatch
):
    calls = install_fixtures(monkeypatch, interrupt=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    output = tmp_path / "interrupted"
    options = {
        "method": "geometry-flow",
        "only_ids": ("capture-000", "capture-001"),
        "save_ids": ("capture-000", "capture-001"),
    }

    with pytest.raises(RuntimeError, match="Intentional evaluator interruption"):
        new_method_geometry.evaluate_new_method(
            manifest, tmp_path, tmp_path / "fixture.pt", output, **options
        )

    assert len(calls) == 2
    assert (output / "capture-errors/00000.npz").is_file()
    assert not (output / "report.json").exists()
    report = new_method_geometry.evaluate_new_method(
        manifest, tmp_path, tmp_path / "fixture.pt", output, resume=True, **options
    )
    assert len(calls) == 3
    assert report["captures"] == 2
    assert report["rejected"] == 1


def test_non_ml_mesh_refuses_a_checkpoint_before_loading_data(tmp_path):
    with pytest.raises(ValueError, match="non-ML mesh scanner accepts no checkpoint"):
        new_method_geometry.evaluate_new_method(
            tmp_path / "manifest.json",
            tmp_path,
            tmp_path / "forbidden.pt",
            tmp_path / "output",
            method="heuristic-mesh",
        )


@pytest.mark.parametrize("method", ["geometry-flow", "distortion-energy"])
def test_learned_methods_still_require_a_completed_checkpoint(tmp_path, method):
    with pytest.raises(ValueError, match="completed checkpoint is required"):
        new_method_geometry.evaluate_new_method(
            tmp_path / "manifest.json",
            tmp_path,
            None,
            tmp_path / "output",
            method=method,
        )


def test_native_mesh_evaluation_constructs_without_learned_weights(
    tmp_path, monkeypatch
):
    calls = install_fixtures(monkeypatch)
    fixture_factory = new_method_geometry.METHODS["geometry-flow"]

    class NoCheckpointScanner:
        def __init__(self, *, device):
            self.scanner = fixture_factory("fixture-only", device=device)
            self.receipt = {"uses_learned_weights": False, "training_captures": 0}
            self.model_hashes = {}

        def scan(self, photo):
            return self.scanner.scan(photo)

    monkeypatch.setitem(
        new_method_geometry.METHODS, "heuristic-mesh", NoCheckpointScanner
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    report = new_method_geometry.evaluate_new_method(
        manifest,
        tmp_path,
        None,
        tmp_path / "mesh-evaluation",
        method="heuristic-mesh",
        only_ids=("capture-000", "capture-001"),
        save_ids=(),
    )
    assert len(calls) == 2
    assert report["captures"] == 2
    assert report["rejected"] == 1
    assert report["protocol"]["checkpoint"]["uses_learned_weights"] is False
    assert report["protocol"]["model_sha256"] == {}
    assert report["target"]["achieved"] is False


@pytest.mark.parametrize(
    "captures,complete,median,p95,achieved",
    [
        (126, True, 0.99, 1.99, True),
        (126, True, 1.0, 1.99, False),
        (126, True, 0.99, 2.0, False),
        (125, False, 0.01, 0.02, False),
    ],
)
def test_target_requires_strict_native_thresholds_and_complete_split(
    captures, complete, median, p95, achieved
):
    status = new_method_geometry.target_status(
        {
            "captures": captures,
            "protocol": {"complete_validation_split": complete},
            "map_error_source_px_all_captures": {"median": median, "p95": p95},
        }
    )
    assert status["achieved"] is achieved
