import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.evaluation import metric_geometry
from oneshotscan.evaluation.geometry_recovery import GeometryEvaluationJournal
from oneshotscan.evaluation.photo_geometry import (
    GRID_HW,
    METRIC_HW,
    rejected_errors,
    unit_lattice,
)
from oneshotscan.pipeline.metric_scanner import scan_spectral_metric


def install_fixed_split_mocks(monkeypatch, tmp_path):
    identifiers = list(metric_geometry.COMMON_CASES)
    identifiers.extend(f"fixture-{index:03d}" for index in range(123))
    xyz = np.concatenate((unit_lattice((9, 7)), np.zeros((9, 7, 1))), axis=-1)
    annotation = unit_lattice((9, 7)) * [29, 19]
    pages = type(
        "FixedPages",
        (),
        {
            "__len__": lambda self: 126,
            "entries": [{"id": identifier} for identifier in identifiers],
            "samples": [{"xyz": xyz} for _ in identifiers],
        },
    )()
    manifest = tmp_path / "fixture-manifest.json"
    manifest.write_text('{"fixture": true}\n')
    called = []
    exported = []

    def compose(received_pages, index, rgb_root, *, isotropic_augmentation):
        assert received_pages is pages
        assert isotropic_augmentation is True
        image = np.full((20, 30, 3), index / 255, dtype=np.float32)
        return (
            image,
            np.ones((20, 30)),
            annotation,
            {"isotropic_augmentation": True, "index": index},
        )

    def scanner(photo, *, metric_method, mesh_hw, maximum_output_edge):
        index = round(float(photo[0, 0, 0]) * 255)
        called.append(index)

        if index % 2:
            raise ValueError("intentional fixture rejection")

        return {"fixture_prediction": True, "diagnostics": {"fixture": "synthetic"}}

    def score(result, photo, mask, xy, received_xyz):
        assert result == {
            "fixture_prediction": True,
            "diagnostics": {"fixture": "synthetic"},
        }
        assert received_xyz is xyz
        errors = {
            "grid_source": np.ones(np.prod(GRID_HW)),
            "grid_normalized": np.ones(np.prod(GRID_HW)) / 2,
            "dense_source": np.ones(np.prod(METRIC_HW)),
            "dense_normalized": np.ones(np.prod(METRIC_HW)) / 2,
        }
        penalty = rejected_errors(photo)

        for key in ("dense_source", "dense_normalized"):
            errors[key][:11] = penalty[key][:11]

        return {
            "status": "ok",
            "relative_aspect_error": 0.1,
            "source_pixel_replay_exact": True,
            "timing_ms": {"total": 1.0},
        }, errors

    def export(directory, identifier, photo, result, record):
        exported.append(identifier)
        return []

    monkeypatch.setattr(metric_geometry, "RGBPages", lambda manifest, split: pages)
    monkeypatch.setattr(metric_geometry, "native_validation_composition", compose)
    monkeypatch.setattr(metric_geometry, "scan_spectral_metric", scanner)
    monkeypatch.setattr(metric_geometry, "score_geometry", score)
    monkeypatch.setattr(metric_geometry, "export_metric_example", export)
    monkeypatch.setattr(metric_geometry, "_source_hashes", lambda: {"fixture": "fixed"})
    return manifest, called, exported


def test_full_count_keeps_rejected_and_unsupported_points_but_fixture_is_not_eligible(
    tmp_path, monkeypatch
):
    manifest, called, exported = install_fixed_split_mocks(monkeypatch, tmp_path)
    output = tmp_path / "evaluation"
    report = metric_geometry.evaluate_metric_geometry(manifest, "fixture-rgb", output)
    summary = report["summary"]
    assert len(called) == summary["captures"] == 126
    assert summary["accepted"] == summary["rejected"] == 63
    assert summary["map_error_source_px_all_captures"]["p95"] == pytest.approx(
        np.hypot(20, 30)
    )
    assert not summary["target"]["eligible_full_protocol"]
    assert not summary["target"]["achieved"]
    assert set(exported) == set(metric_geometry.COMMON_CASES)
    assert len(list((output / "capture-errors").glob("*.npz"))) == 126
    assert (
        summary["map_error_regions"]["regions"]["page_margin_5percent"][
            "rejected_captures_with_region"
        ]
        == 63
    )
    assert json.loads((output / "report.json").read_text())["summary"] == summary

    with pytest.raises(FileExistsError, match="complete report"):
        metric_geometry.evaluate_metric_geometry(
            manifest, "fixture-rgb", output, resume=True
        )


def test_native_evaluation_recovers_exact_cached_captures_after_interruption(
    tmp_path, monkeypatch
):
    manifest, called, _ = install_fixed_split_mocks(monkeypatch, tmp_path)
    output = tmp_path / "interrupted"
    original = GeometryEvaluationJournal.save

    def stop_after_second(self, position, identity, record, errors):
        original(self, position, identity, record, errors)

        if position == 1:
            raise RuntimeError(
                "intentional interruption after the complete second capture"
            )

    monkeypatch.setattr(GeometryEvaluationJournal, "save", stop_after_second)

    with pytest.raises(RuntimeError, match="intentional interruption"):
        metric_geometry.evaluate_metric_geometry(manifest, "fixture-rgb", output)

    assert called == [0, 1]
    assert not (output / "report.json").exists()
    monkeypatch.setattr(GeometryEvaluationJournal, "save", original)
    called.clear()
    report = metric_geometry.evaluate_metric_geometry(
        manifest, "fixture-rgb", output, resume=True
    )
    assert called == list(range(2, 126))
    assert report["resources"]["reused_complete_captures"] == 2
    assert report["summary"]["captures"] == 126
    assert report["summary"]["rejected"] == 63


def test_case_probe_is_explicit_and_cannot_qualify(tmp_path, monkeypatch):
    manifest, called, _ = install_fixed_split_mocks(monkeypatch, tmp_path)
    report = metric_geometry.evaluate_metric_geometry(
        manifest,
        "fixture-rgb",
        tmp_path / "three-case-probe",
        case_ids=list(metric_geometry.COMMON_CASES),
    )
    assert called == [0, 1, 2]
    assert report["summary"]["captures"] == 3
    assert not report["summary"]["target"]["eligible_full_protocol"]


def test_native_example_exports_actual_geometry_and_raw_illumination(tmp_path):
    photo = np.full((120, 160, 3), [0.1, 0.25, 0.16], dtype=np.float32)
    cv2.rectangle(photo, (29, 19), (132, 101), (0.9, 0.9, 0.9), -1)
    result = scan_spectral_metric(
        photo,
        metric_method="isotropic-control",
        mesh_hw=(17, 13),
        output_grid_hw=(31, 23),
        maximum_output_edge=256,
    )
    artifacts = metric_geometry.export_metric_example(
        tmp_path / "examples", "synthetic-control", photo, result, {"status": "ok"}
    )
    assert len(artifacts) == 10

    for artifact in artifacts:
        assert Path(artifact["path"]).is_file()
        assert file_hash(artifact["path"]) == artifact["sha256"]

    raw = np.load(
        tmp_path / "examples/synthetic-control-illumination-raw.npy", allow_pickle=False
    )
    np.testing.assert_array_equal(raw, result["restoration"].illumination)

    with np.load(
        tmp_path / "examples/synthetic-control-metric-evidence.npz", allow_pickle=False
    ) as fields:
        np.testing.assert_array_equal(
            fields["sampled_source_xy"], result["metric"]["sampled_source_xy"]
        )
        assert fields["sampled_source_xy"].shape == (17, 13, 2)

    image = cv2.imread(str(tmp_path / "examples/synthetic-control-input.png"))
    assert image.shape[:2] == photo.shape[:2]
