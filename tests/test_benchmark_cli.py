from copy import deepcopy
from types import SimpleNamespace

import pytest

from oneshotscan.markers.benchmark_assets import file_sha256, verify_benchmark_freeze
from oneshotscan.markers.benchmark_cli import (
    PROJECT,
    create_freeze,
    parser,
    research_quality_gate,
    run_phase,
    validate_development_ancestry,
)
from oneshotscan.data.io import write_json
from oneshotscan.markers.qualification import RESEARCH_TARGETS


def quality_fixture():
    detection = {
        "summary": {
            "reference_verified_dense": {"index_error_rate_among_assigned": 0.0001}
        }
    }
    restoration = {
        "summary": {
            "graph-dense-bilinear": {
                "captures": 100,
                "successful": 95,
                "all_reference_recall_1px": 0.95,
                "all_reference_recall_1px_native_source": 0.8,
                "pooled_map_p95_error_512px": 0.5,
            }
        }
    }
    return detection, restoration


def test_research_gate_preserves_thresholds_frames_and_missing_denominator():
    detection, restoration = quality_fixture()
    result = research_quality_gate(detection, restoration)

    assert result["result"] == "pass"
    assert result["limits"] == RESEARCH_TARGETS

    for key, value in (
        ("successful", 94),
        ("all_reference_recall_1px", 0.949),
        ("pooled_map_p95_error_512px", 0.501),
    ):
        changed = deepcopy(restoration)
        changed["summary"]["graph-dense-bilinear"][key] = value

        assert research_quality_gate(detection, changed)["result"] == "fail"

    for index_error in (None, float("nan"), 0.00201):
        detection["summary"]["reference_verified_dense"][
            "index_error_rate_among_assigned"
        ] = index_error

        assert research_quality_gate(detection, restoration)["result"] == "fail"


def ancestry_fixture():
    entries = [
        {
            "geometry_id": f"numerical-training-ancestry-{index}",
            "source_dataset": "uvdoc-raw",
            "split": "train",
        }
        for index in range(774)
    ]
    entries += [
        {
            "geometry_id": f"numerical-validation-ancestry-{index}",
            "source_dataset": "uvdoc-raw",
            "split": "validation",
        }
        for index in range(126)
    ]
    metadata = {
        "training_sources": ["uvdoc-raw"],
        "train_geometries": [e["geometry_id"] for e in entries[:774]],
        "validation_geometries": [e["geometry_id"] for e in entries[774:]],
    }
    appearance = {
        "fit_split": "train",
        "source_dataset": "uvdoc-raw",
        "training_captures": [
            {"split": "train", "geometry_id": entries[0]["geometry_id"]}
        ],
    }
    plan = {"lock": {"geometry_ids": ["09_00000_1", "11_00001_1"]}}
    return metadata, entries, appearance, plan


def test_ancestry_guard_checks_geometry_sets_and_appearance_fit_split():
    metadata, entries, appearance, plan = ancestry_fixture()
    result = validate_development_ancestry(metadata, entries, appearance, plan)

    assert result["geometry_overlap"] == 0
    assert result["test_geometries"] == ["uvdoc-raw-09-00000", "uvdoc-raw-11-00001"]

    changed = deepcopy(entries)
    changed[0]["source_dataset"] = "synthetic-strip"

    with pytest.raises(ValueError, match="UVDoc-only"):
        validate_development_ancestry(metadata, changed, appearance, plan)

    changed = deepcopy(appearance)
    changed["training_captures"][0]["geometry_id"] = entries[-1]["geometry_id"]

    with pytest.raises(ValueError, match="training-only"):
        validate_development_ancestry(metadata, entries, changed, plan)

    entries[0]["geometry_id"] = "uvdoc-raw-09-00000"
    metadata["train_geometries"][0] = "uvdoc-raw-09-00000"

    with pytest.raises(ValueError, match="disjoint"):
        validate_development_ancestry(metadata, entries, appearance, plan)


def test_every_test_phase_requires_opt_in_before_any_io():
    for phase in ("download", "import", "detect", "restore", "pair", "text", "qualify"):
        arguments = parser().parse_args([phase])

        with pytest.raises(ValueError, match="frozen-test opt-in"):
            run_phase(arguments)


def test_detect_phase_preserves_frozen_profile_and_explicit_gpu(monkeypatch, tmp_path):
    received = {}

    def evaluator(*args, **kwargs):
        received.update(args=args, **kwargs)
        return {"called": True}

    monkeypatch.setattr(
        "oneshotscan.markers.benchmark_cli.verify_test_dataset", lambda *args: {}
    )
    monkeypatch.setattr("oneshotscan.markers.quality.evaluate_uv_graph", evaluator)
    arguments = SimpleNamespace(
        phase="detect",
        allow_test=True,
        freeze=str(tmp_path / "freeze.json"),
        dataset="unopened-numerical-dataset",
        runtime="float",
    )
    result = run_phase(arguments)

    assert result["called"]
    assert received["device"] == "cuda"
    assert received["split"] == "test" and received["allow_test"]
    assert received["reference_mode"] == "coded"
    assert received["direction_mode"] == "macro-tps"
    assert received["input_frame"] == "uvdoc-canvas"
    assert received["inference_input"] == "native"
    assert received["tflite_path"] is None

    arguments.runtime = "int8"
    run_phase(arguments)

    assert received["device"] == "cpu"
    assert received["tflite_path"] == tmp_path / "detector.int8.tflite"


def test_fresh_freeze_pins_real_development_assets_without_opening_test(tmp_path):
    run = PROJECT / "artifacts/uvdoc-hierarchical-pyramid-native-12000"

    if not (run / "calibrated-3px.pt").is_file():
        pytest.skip("The UVDoc development candidate is not installed")

    lock = PROJECT / "data/uvdoc-coded-benchmark-lock.json"
    index = PROJECT / "artifacts/quality-diagnosis/uvdoc-benchmark-index.json"
    output = tmp_path / "frozen-development-only"
    freeze = create_freeze(
        run,
        PROJECT / "data/uvdoc-hierarchical-development-512/manifest.json",
        PROJECT / "artifacts/quality-diagnosis/uvdoc-train-appearance-v1.npz",
        lock,
        index,
        output,
    )
    verified = verify_benchmark_freeze(output / "freeze.json", lock, index)

    assert freeze == verified
    assert freeze["development_quality"]["result"] == "pass"
    assert freeze["development_hybrid_drift"]["result"] == "pass"
    assert freeze["standalone_raw_detector_gate"]["result"] == "fail"
    assert freeze["assets"]["detector.pt"] == file_sha256(run / "calibrated-3px.pt")
    assert not freeze["scope"]["mobile_hardware_validated"]
    assert len(freeze["ancestry"]["test_geometries"]) == 50

    with pytest.raises(FileExistsError, match="fresh directory"):
        create_freeze(run, "unused", "unused", lock, index, output)

    changed = deepcopy(freeze)
    changed["inference"]["constrain_references"] = False
    write_json(output / "freeze.json", changed)

    with pytest.raises(ValueError, match="protocol"):
        verify_benchmark_freeze(output / "freeze.json", lock, index)
