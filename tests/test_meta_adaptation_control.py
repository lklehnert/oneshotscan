import copy

import numpy as np
import pytest
import torch

from oneshotscan.data import training_policy
from oneshotscan.evaluation import meta_adaptation_control as implementation
from oneshotscan.geometry.cyclic_equivariance import CyclicConfig, CyclicPageMap
from oneshotscan.geometry.meta_adaptation import (
    AdaptationConfig,
    load_adaptation_model,
    probe_homography,
)

from test_cyclic_training_control import fixed_source as base_fixed_source


@pytest.fixture
def fixed_source(base_fixed_source, monkeypatch):
    data, manifest, payload = base_fixed_source

    for entry in payload["samples"]:
        if entry["source_dataset"] == "doc3d":
            entry["black_background_fraction"] = 0.0

    monkeypatch.setattr(training_policy, "load_rgb_manifest", lambda path: payload)
    return data, manifest, payload


def test_preparation_uses_pixel_extents_and_the_same_rgb_preprocessor(fixed_source):
    data, manifest, _ = fixed_source
    learner = CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    prepared, ids, fine, identity = implementation.prepare_data(data, manifest, learner)
    assert prepared[0].shape == (8, 3, 65, 65)
    assert prepared[1].shape == (8, 9, 9, 2)
    np.testing.assert_allclose(prepared[1][0, 0, 0], [100.5 / 640, 100.5 / 640])
    np.testing.assert_allclose(prepared[1][0, -1, -1], [500.5 / 640, 500.5 / 640])
    torch.testing.assert_close(prepared[0], torch.full_like(prepared[0], 0.9))
    assert len(ids) == 8
    assert identity["training_captures_by_source"] == {"doc3d": 4, "uvdoc-raw": 4}


def test_training_draws_are_balanced_seeded_and_image_local():
    sources = ["doc3d"] * 4 + ["uvdoc-raw"] * 4
    first = implementation.training_draw(1, sources, 19)
    repeated = implementation.training_draw(1, sources, 19)
    later = implementation.training_draw(2, sources, 19)
    np.testing.assert_array_equal(first[0], repeated[0])
    np.testing.assert_array_equal(first[2], repeated[2])
    assert first[1] == repeated[1]
    assert len(set(first[0])) == 4
    assert sum(sources[index] == "doc3d" for index in first[0]) == 2
    assert len(set(first[2])) == 4
    assert not np.array_equal(first[2], later[2])


@pytest.mark.parametrize("regime", ["meta", "joint"])
def test_outer_training_updates_the_learner_without_mutating_it_before_backward(regime):
    torch.manual_seed(411)
    model = CyclicPageMap(
        CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    )
    image = torch.rand(1, 3, 65, 65)
    target = 0.5 + model.nominal_centered[None]
    aspect = torch.tensor([0.3])
    initial_hash = implementation.state_hash(model)
    loss, diagnostics = implementation.task_objective(
        model, image, target, aspect, probe_homography(17), AdaptationConfig(), regime
    )
    assert implementation.state_hash(model) == initial_hash
    assert all(parameter.grad is None for parameter in model.parameters())
    assert np.isfinite(list(diagnostics.values())).all()
    loss.backward()

    for parameter in (model.lift[0].weight, model.geometry.weight, model.aspect.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_annotation_scoring_gauge_is_applied_only_after_predictions(fixed_source):
    data, manifest, _ = fixed_source
    learner = CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    prepared, ids, fine, _ = implementation.prepare_data(data, manifest, learner)
    predictions = [
        (np.rot90(prepared[1][index].numpy(), 1), -float(prepared[2][index]))
        for index in range(8)
    ]
    score = implementation.score_predictions(predictions, prepared, fine, ids)
    assert score["query_analysis640_px"]["maximum"] == 0
    assert score["dense_analysis640_px"]["maximum"] < 1e-4
    assert all(record["absolute_log_aspect"] == 0 for record in score["captures"])
    assert score["qualifies_scanner_accuracy"] is False


def test_nonfinite_training_scoring_sites_are_penalized_and_retained(fixed_source):
    data, manifest, _ = fixed_source
    learner = CyclicConfig(input_edge=65, grid_edge=9, mode="conventional-control")
    prepared, ids, fine, _ = implementation.prepare_data(data, manifest, learner)
    predictions = [(np.full((9, 9, 2), np.nan), 0.0) for _ in ids]
    score = implementation.score_predictions(predictions, prepared, fine, ids)
    assert len(score["captures"]) == 8
    assert score["query_analysis640_px"]["median"] == np.sqrt(2) * 640
    assert score["dense_analysis640_px"]["p95"] == np.sqrt(2) * 640


def test_paired_short_lifecycle_retains_reset_updates_and_identical_initialization(
    fixed_source, tmp_path
):
    data, manifest, _ = fixed_source
    results = {}
    previous = torch.are_deterministic_algorithms_enabled()

    try:
        for regime in ("meta", "joint"):
            output = tmp_path / regime
            result = implementation.train(
                data,
                manifest,
                output,
                steps=1,
                device="cpu",
                input_edge=65,
                grid_edge=9,
                regime=regime,
            )
            results[regime] = result
            assert result["complete"]
            assert result["qualifies_scanner_accuracy"] is False
            assert result["steps"] == 1
            assert result["final"]["cross_image_parameter_carryover"] is False
            assert result["final"]["inference_geometry_annotation_access"] is False
            assert len(result["final"]["adaptation"]) == 8
            assert (output / "recovery.pt").exists()
            loaded, config, loaded_regime = load_adaptation_model(output / "model.pt")
            assert loaded_regime == regime
            assert implementation.state_hash(loaded) == result["final_state_sha256"]

            with pytest.raises(FileExistsError, match="fresh"):
                implementation.train(data, manifest, output, device="cpu")
    finally:
        torch.use_deterministic_algorithms(previous)

    comparison = implementation.compare_training_controls(
        results["meta"], results["joint"]
    )
    assert comparison["qualifies_scanner_accuracy"] is False
    assert comparison["usefulness_gate_passed"] is False

    for field in comparison["paired_fields"]:
        assert results["meta"][field] == results["joint"][field]

    changed = copy.deepcopy(results["joint"])
    changed["initial_state_sha256"] = "changed"

    with pytest.raises(ValueError, match="not paired"):
        implementation.compare_training_controls(results["meta"], changed)


def test_comparison_requires_improvement_in_both_quantiles():
    def result(regime, before, after):
        values = {
            field: "paired"
            for field in (
                "learner",
                "adaptation",
                "self_supervision_weight",
                "normalization",
                "data",
                "training_background_policy",
                "prepared_rgb_sha256",
                "initial_state_sha256",
                "draw_schedule_sha256",
                "steps",
                "batch_size",
                "seed",
                "parameters",
                "source_sha256",
            )
        }
        values.update(
            {
                "regime": regime,
                "complete": True,
                "final": {
                    "before": {"dense_analysis640_px": before},
                    "after": {"dense_analysis640_px": after},
                },
            }
        )
        return values

    meta = result("meta", {"median": 1.1, "p95": 4}, {"median": 0.5, "p95": 2})
    joint = result("joint", {"median": 1.2, "p95": 4}, {"median": 0.6, "p95": 2.5})
    assert implementation.compare_training_controls(meta, joint)[
        "usefulness_gate_passed"
    ]
    joint["final"]["after"]["dense_analysis640_px"]["p95"] = 1.9
    assert not implementation.compare_training_controls(meta, joint)[
        "usefulness_gate_passed"
    ]


@pytest.mark.parametrize(
    "options", [{"steps": 0}, {"steps": True}, {"regime": "other"}]
)
def test_invalid_experiments_fail_before_loading_or_creating_output(tmp_path, options):
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="Unsupported"):
        implementation.train("absent", "absent", output, device="cpu", **options)

    assert not output.exists()


def test_future_training_rejects_the_flagged_legacy_fraction_before_model_creation(
    fixed_source, tmp_path, monkeypatch
):
    data, manifest, payload = fixed_source
    payload["samples"][0]["black_background_fraction"] = 0.6267860997194042
    output = tmp_path / "blocked"

    def unexpected_learner(*args, **kwargs):
        raise AssertionError("The learner must not be constructed for blocked data")

    monkeypatch.setattr(implementation, "CyclicPageMap", unexpected_learner)

    with pytest.raises(ValueError, match="background policy rejects"):
        implementation.train(
            data, manifest, output, steps=1, device="cpu", input_edge=65, grid_edge=9
        )

    assert not output.exists()
