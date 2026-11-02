from dataclasses import asdict
import hashlib
import json

import numpy as np
import pytest
import torch

from oneshotscan.data.training_policy import audit_training_backgrounds
from oneshotscan.evaluation import meta_adaptation_probe as implementation
from oneshotscan.evaluation.meta_adaptation_control import prepare_data, state_hash
from oneshotscan.geometry.cyclic_equivariance import CyclicConfig, CyclicPageMap
from oneshotscan.geometry.meta_adaptation import (
    AdaptationConfig,
    probe_homography,
    save_adaptation_model,
    transform_positions,
)

from test_cyclic_training_control import fixed_source  # noqa: F401


def probe_identity():
    return {
        "adaptation": {"probe_seed": 49123},
        "data": {
            "samples": [
                {"source_dataset": source}
                for source in ["doc3d"] * 4 + ["uvdoc-raw"] * 4
            ]
        },
        "steps": 2,
        "seed": 49123,
    }


def test_generated_query_seeds_are_disjoint_from_every_training_probe():
    summary = probe_identity()
    implementation.verify_disjoint_probes([summary], implementation.SHIFT_SEEDS)
    sources = [sample["source_dataset"] for sample in summary["data"]["samples"]]
    _, _, seeds = implementation.training_draw(1, sources, summary["seed"])

    for collision in (49123, int(seeds[0])):
        with pytest.raises(ValueError, match="reuses"):
            implementation.verify_disjoint_probes([summary], (collision,))


@pytest.mark.parametrize("seeds", [(), (1, 1), (-1,), (True,)])
def test_query_seed_identity_rejects_invalid_controls(seeds):
    with pytest.raises(ValueError, match="distinct"):
        implementation.verify_disjoint_probes([probe_identity()], seeds)


def test_inverse_view_scoring_keeps_the_original_coordinate_frame_and_aspect():
    target = torch.rand(1, 9, 9, 2, dtype=torch.float64)
    aspect = torch.tensor([0.3], dtype=torch.float64)
    matrix = probe_homography(11003)
    transformed = transform_positions(target, matrix)
    restored, actual_aspect = implementation.restore_prediction(
        (transformed, aspect), matrix
    )
    np.testing.assert_allclose(restored, target[0].numpy(), rtol=0, atol=1e-14)
    assert actual_aspect == float(aspect[0])


def test_known_view_lifecycle_scores_every_query_and_preserves_the_base_state(
    fixed_source, tmp_path, monkeypatch
):
    data, manifest, payload = fixed_source

    for entry in payload["samples"]:
        if entry["source_dataset"] == "doc3d":
            entry["black_background_fraction"] = 0.0

    config = CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    adaptation = AdaptationConfig()
    prepared, ids, fine, identity = prepare_data(data, manifest, config)
    directories = {}
    monkeypatch.setattr(implementation, "SHIFT_SEEDS", (11003,))

    for regime in ("meta", "joint"):
        directory = tmp_path / regime
        directory.mkdir()
        directories[regime] = directory
        torch.manual_seed(91)
        model = CyclicPageMap(config)
        save_adaptation_model(directory / "model.pt", model, adaptation, regime)
        summary = {
            "complete": True,
            "regime": regime,
            "learner": asdict(config),
            "adaptation": asdict(adaptation),
            "self_supervision_weight": 0.1,
            "normalization": "pixel-extent",
            "data": identity,
            "training_background_policy": audit_training_backgrounds(payload, ids),
            "prepared_rgb_sha256": hashlib.sha256(
                prepared[0].numpy().tobytes()
            ).hexdigest(),
            "initial_state_sha256": state_hash(model),
            "final_state_sha256": state_hash(model),
            "model_sha256": implementation.file_hash(directory / "model.pt"),
            "draw_schedule_sha256": "same",
            "steps": 2,
            "batch_size": 4,
            "seed": 49123,
            "parameters": sum(value.numel() for value in model.parameters()),
            "source_sha256": implementation.training_source_hashes(),
            "final": {
                phase: {"dense_analysis640_px": {"median": 10, "p95": 20}}
                for phase in ("before", "after")
            },
        }
        (directory / "summary.json").write_text(json.dumps(summary))

    output = tmp_path / "probe"
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        report = implementation.evaluate(
            data,
            manifest,
            directories["meta"],
            directories["joint"],
            output,
            device="cpu",
        )
    finally:
        torch.use_deterministic_algorithms(previous)

    assert report["complete"]
    assert report["qualifies_scanner_accuracy"] is False
    assert report["original_capacity_comparison"]["usefulness_gate_passed"] is False
    assert report["comparison"]["original_capacity_gate_replaced"] is False
    assert report["comparison"]["diagnostic_support"] is False
    assert (output / "report.json").exists()

    for score in report["scores"].values():
        assert score["queries"] == 8
        assert score["base_state_unchanged"]
        assert score["inference_geometry_annotation_access"] is False
        assert score["cross_image_parameter_carryover"] is False
        assert len(score["after"]["captures"]) == 8

    with pytest.raises(FileExistsError, match="fresh"):
        implementation.evaluate(
            data,
            manifest,
            directories["meta"],
            directories["joint"],
            output,
            device="cpu",
        )

    summary_path = directories["joint"] / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["model_sha256"] = "changed"
    summary_path.write_text(json.dumps(summary))

    with pytest.raises(ValueError, match="no longer matches"):
        implementation.evaluate(
            data,
            manifest,
            directories["meta"],
            directories["joint"],
            tmp_path / "changed",
            device="cpu",
        )

    assert not (tmp_path / "changed").exists()


def test_diagnostic_comparison_includes_the_unadapted_joint_control():
    def score(before, after):
        return {
            "queries": 32,
            "query_rgb_sha256": "same",
            "before": {"dense_analysis640_px": before},
            "after": {"dense_analysis640_px": after},
        }

    meta = score({"median": 10, "p95": 20}, {"median": 2, "p95": 4})
    joint = score({"median": 1, "p95": 3}, {"median": 8, "p95": 15})
    assert not implementation.compare_shift_scores(meta, joint)["diagnostic_support"]
    joint["before"]["dense_analysis640_px"] = {"median": 3, "p95": 5}
    assert implementation.compare_shift_scores(meta, joint)["diagnostic_support"]
    joint["query_rgb_sha256"] = "changed"

    with pytest.raises(ValueError, match="identical"):
        implementation.compare_shift_scores(meta, joint)
