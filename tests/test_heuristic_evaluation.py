"""Shared native scoring and journal controls for the classical scanner."""

import json

import numpy as np
import pytest

from oneshotscan.evaluation import heuristic_geometry
from oneshotscan.evaluation.photo_geometry import (
    METRIC_HW,
    score_geometry,
    unit_lattice,
)
from oneshotscan.geometry.heuristic_evidence import PageEvidence
from oneshotscan.geometry.interpolation import BackwardMap
from oneshotscan.geometry.resample import resample_bilinear_tiled
from oneshotscan.geometry.ribbon_geometry import RibbonCamera, RibbonFit
from oneshotscan.pipeline.heuristic_scanner import HeuristicScan


def complete_scan():
    camera = RibbonCamera(
        np.zeros(3), np.array([0, 0, 2]), 300, 1.2, np.zeros(4), (240, 300)
    )
    xy = camera.grid((181, 151)).astype(np.float32)
    valid = np.ones(xy.shape[:2], dtype=bool)
    mask = np.zeros(camera.image_hw, dtype=bool)
    mask[25:215, 70:230] = True
    backward = BackwardMap(
        xy,
        valid,
        valid.astype(np.float32),
        {"predicted_mask_footprint_coverage": 1.0},
        source_mask=mask,
    )
    source = (
        np.random.default_rng(431)
        .uniform(0.1, 0.95, (*camera.image_hw, 3))
        .astype(np.float32)
    )
    sampled = resample_bilinear_tiled(source, backward)
    corners = camera.project(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    evidence = PageEvidence(
        corners, (), corners, mask, (), {"uses_learned_weights": False}
    )
    geometry = RibbonFit(camera, np.zeros(0), {"uses_learned_weights": False})
    scan = HeuristicScan(
        evidence,
        geometry,
        backward,
        sampled.image,
        np.ones_like(sampled.image),
        sampled.image,
        {"total_seconds": 0.1, "width_over_height": 1 / 1.2},
    )
    return source, scan


def test_shared_native_scorer_retains_exact_source_replay():
    source, scan = complete_scan()
    material = unit_lattice((9, 7))
    annotation = scan.geometry.camera.project(material)
    xyz = scan.geometry.camera.surface(material)
    record, errors = score_geometry(
        heuristic_geometry.scoreable_result(scan),
        source,
        scan.evidence.mask,
        annotation,
        xyz,
    )
    assert record["source_pixel_replay_exact"] is True
    assert record["map_error_source_px"]["p95"] < 1e-4
    assert errors["dense_source"].shape == (np.prod(METRIC_HW),)


def test_saved_example_includes_raw_illumination_and_actual_samples(tmp_path):
    source, scan = complete_scan()
    output = tmp_path / "example"
    heuristic_geometry.save_example(output, source, scan)
    assert {path.name for path in output.iterdir()} == {
        "input.png",
        "sampled-points.png",
        "trace-scores.png",
        "scan.png",
        "illumination.png",
        "corrected.png",
        "geometry.npz",
        "diagnostics.json",
    }

    with np.load(output / "geometry.npz", allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["illumination"], scan.illumination)

    metadata = json.loads((output / "diagnostics.json").read_text())
    assert metadata["status"] == "ok"


def test_rejection_keeps_full_native_diagonal_penalty(tmp_path, monkeypatch):
    material = unit_lattice((9, 7))
    image = np.full((80, 120, 3), 0.6, dtype=np.float32)
    xyz = np.dstack((material, np.ones(material.shape[:2])))

    class Pages:
        entries = [{"id": f"capture-{index:03d}"} for index in range(126)]
        samples = [{"xyz": xyz} for _ in range(126)]

        def __init__(self, *arguments):
            pass

        def __len__(self):
            return 126

    def composition(*arguments, **keywords):
        return image, np.ones(image.shape[:2]), material * [119, 79], {"test": True}

    def reject(*arguments, **keywords):
        raise ValueError("No complete high-contrast page contour was found")

    monkeypatch.setattr(heuristic_geometry, "RGBPages", Pages)
    monkeypatch.setattr(
        heuristic_geometry, "native_validation_composition", composition
    )
    monkeypatch.setattr(heuristic_geometry, "scan_heuristic", reject)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}\n")
    output = tmp_path / "evaluation"
    report = heuristic_geometry.evaluate_heuristic(
        manifest, tmp_path, output, only_ids=("capture-000",), save_ids=("capture-000",)
    )
    assert report["captures"] == 1
    assert report["rejected"] == 1
    assert report["protocol"]["complete_validation_split"] is False
    assert report["protocol"]["ground_truth_in_scanner_inputs"] is False
    assert report["map_error_source_px_all_captures"]["median"] == pytest.approx(
        np.hypot(80, 120)
    )
    assert (output / "capture-errors/00000.npz").is_file()
    assert (output / "examples/capture-000/input.png").is_file()

    with pytest.raises(FileExistsError, match="complete report"):
        heuristic_geometry.evaluate_heuristic(
            manifest,
            tmp_path,
            output,
            only_ids=("capture-000",),
            save_ids=("capture-000",),
            resume=True,
        )
