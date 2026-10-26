from dataclasses import asdict
import json

import pytest
import torch

from oneshotscan.data.rgb_data import file_hash
from oneshotscan.lighting.experiment import train_experiment
from oneshotscan.lighting.paired_data import PredictedLightingPairs
from oneshotscan.lighting.photo_training import (
    correction_fields,
    correction_forward,
    evaluate_correction,
    evaluate_sh,
    sh_forward,
)
from oneshotscan.lighting.raw_sh import RawRGBLightingNet, load_raw_sh_checkpoint
from oneshotscan.lighting.roi_correction import (
    ROICorrectionNet,
    load_roi_correction_checkpoint,
)
from oneshotscan.lighting.illumination_shadow import corrected_shadow_pixels
from torch.utils.data import default_collate

from test_photo_lighting_pairs import cache_manifest


def batch_fixture(tmp_path):
    manifest, _ = cache_manifest(tmp_path)
    dataset = PredictedLightingPairs(manifest, "validation", augment=False)
    return dataset, default_collate([dataset[0]])


def test_raw_sh_supervision_and_correction_have_finite_useful_gradients(tmp_path):
    _, batch = batch_fixture(tmp_path)
    sh = RawRGBLightingNet()
    values = sh_forward(sh, batch)
    values["loss"].backward()
    assert torch.isfinite(values["loss"])
    assert sh.head.weight.grad.abs().sum() > 0
    sh.zero_grad(set_to_none=True)
    sh.eval().requires_grad_(False)
    correction = ROICorrectionNet()
    result = correction_forward(correction, sh, batch)
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert correction.roi_head.weight.grad.abs().sum() > 0
    assert correction.base.coarse_head.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in sh.parameters())
    assert all(not parameter.requires_grad for parameter in sh.parameters())


def test_correction_prior_never_receives_scoring_mask(tmp_path, monkeypatch):
    import oneshotscan.lighting.photo_training as module

    _, batch = batch_fixture(tmp_path)
    sh = RawRGBLightingNet().eval()
    correction = ROICorrectionNet().eval()
    received = []
    real_prior = module.shadow_prior

    def record_prior(image, valid):
        received.append(valid.clone())
        return real_prior(image, valid)

    monkeypatch.setattr(module, "shadow_prior", record_prior)

    with torch.no_grad():
        first = correction_fields(correction, sh, batch)
        altered = {**batch, "valid": torch.zeros_like(batch["valid"])}
        second = correction_fields(correction, sh, altered)

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert len(received) == 2
    assert all(torch.equal(mask, batch["scan_valid"]) for mask in received)


@pytest.mark.parametrize("ablation", [None, "sh", "roi", "geometry"])
def test_conditioning_ablations_change_only_the_requested_input(tmp_path, ablation):
    _, batch = batch_fixture(tmp_path)
    batch["geometry"] = torch.rand_like(batch["geometry"])
    batch["roi"] = torch.rand_like(batch["roi"])
    originals = {
        name: value.clone()
        for name, value in batch.items()
        if isinstance(value, torch.Tensor)
    }
    sh = RawRGBLightingNet().eval()
    received = {}

    class CaptureInputs(torch.nn.Module):
        def forward(self, image, prior, support, geometry, coefficients, roi):
            received.update(geometry=geometry, coefficients=coefficients, roi=roi)
            return torch.ones_like(image)

    with torch.no_grad():
        expected_coefficients = sh(batch["original_rgb"])
        correction_fields(CaptureInputs(), sh, batch, ablation=ablation)

    if ablation == "sh":
        expected_coefficients[:, :, 1:] = 0

    torch.testing.assert_close(received["coefficients"], expected_coefficients)
    expected_roi = (
        batch["scan_valid"][:, None].to(batch["roi"].dtype)
        if ablation == "roi"
        else batch["roi"]
    )
    torch.testing.assert_close(received["roi"], expected_roi)
    expected_geometry = batch["geometry"].clone()

    if ablation == "geometry":
        expected_geometry[:, :7] = 0
        expected_geometry[:, 2] = 1

    torch.testing.assert_close(received["geometry"], expected_geometry)

    for name, value in originals.items():
        torch.testing.assert_close(batch[name], value, rtol=0, atol=0)


def test_lighting_validation_keeps_rejected_captures_and_reports_ablations(tmp_path):
    dataset, _ = batch_fixture(tmp_path)
    sh = RawRGBLightingNet().eval()
    correction = ROICorrectionNet().eval()

    with torch.inference_mode():
        sh_result = evaluate_sh(sh, dataset)
        result = evaluate_correction(correction, sh, dataset, ablations=True)

    assert sh_result["accepted"] == result["accepted"] == 1
    assert sh_result["rejected_upstream"] == result["rejected_upstream"] == 1
    assert result["unavailable_reference"] == 0
    assert len(result["records"]) == 2
    methods = result["methods"]
    assert set(methods) == {
        "uncorrected",
        "corrected",
        "classical_prior",
        "without_sh",
        "without_roi",
        "without_geometry",
    }
    expected = (methods["corrected"]["accepted_balanced_mae"] + 1) / 2
    assert result["selection_score"] == pytest.approx(expected)
    assert sh_result["selection_score"] == pytest.approx(
        (sh_result["accepted_linear_field_mae"] + 1.5) / 2
    )
    json.dumps(result, allow_nan=False)


def test_selected_checkpoints_load_and_interrupted_training_replays_exactly(tmp_path):
    manifest, _ = cache_manifest(tmp_path)

    def datasets():
        return (
            PredictedLightingPairs(manifest, "train", seed=181),
            PredictedLightingPairs(manifest, "validation", augment=False),
        )

    def run(output, loss=sh_forward, *, resume=False):
        train, validation = datasets()
        return train_experiment(
            RawRGBLightingNet,
            train,
            validation,
            output,
            metadata={"training_sources": ["uvdoc-raw"]},
            loss_function=loss,
            evaluate=evaluate_sh,
            steps=4,
            batch_size=1,
            device="cpu",
            checkpoint_every=1,
            validate_every=2,
            resume=resume,
        )

    complete = tmp_path / "complete"
    run(complete)
    interrupted = tmp_path / "interrupted"
    calls = 0

    def fail_on_third_batch(model, batch):
        nonlocal calls
        calls += 1

        if calls == 3:
            raise RuntimeError("intentional interruption after checkpoint")

        return sh_forward(model, batch)

    with pytest.raises(RuntimeError, match="intentional interruption"):
        run(interrupted, fail_on_third_batch)

    run(interrupted, resume=True)
    uninterrupted_model, metadata = load_raw_sh_checkpoint(complete / "best.pt")
    recovered_model, recovered_metadata = load_raw_sh_checkpoint(
        interrupted / "best.pt"
    )
    assert metadata["best_step"] == recovered_metadata["best_step"]

    for name, value in uninterrupted_model.state_dict().items():
        torch.testing.assert_close(
            value, recovered_model.state_dict()[name], rtol=0, atol=0
        )

    original = torch.load(complete / "latest.pt", weights_only=True)
    restored = torch.load(interrupted / "latest.pt", weights_only=True)
    assert original["step"] == restored["step"] == 4

    for name, value in original["model"].items():
        torch.testing.assert_close(value, restored["model"][name], rtol=0, atol=0)

    with pytest.raises(ValueError, match="already completed"):
        run(interrupted, resume=True)


def test_correction_selected_checkpoint_matches_runtime_gain_replay(tmp_path):
    from oneshotscan.lighting.experiment import save_selected

    _, batch = batch_fixture(tmp_path)
    sh = RawRGBLightingNet().eval()
    model = ROICorrectionNet().eval()
    save_selected(
        tmp_path,
        model,
        {"training_sources": ["uvdoc-raw"]},
        3,
        {"selection_score": 0.1},
    )
    loaded, metadata = load_roi_correction_checkpoint(tmp_path / "best.pt")
    assert asdict(loaded.config) == asdict(model.config)
    assert metadata["best_step"] == 3

    with torch.inference_mode():
        expected = correction_fields(model, sh, batch)
        actual = correction_fields(loaded, sh, batch)
        corrected, gain = corrected_shadow_pixels(batch["image"], actual, loaded.config)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        corrected, (batch["image"] * gain).clamp(0, 1), rtol=0, atol=0
    )
    assert file_hash(tmp_path / "best.pt")


def test_complete_lighting_evaluator_preserves_matching_checkpoint_contract(tmp_path):
    import importlib.util
    from pathlib import Path

    from oneshotscan.lighting.experiment import save_selected

    script = Path(__file__).resolve().parents[1] / "scripts/evaluate_photo_lighting.py"
    specification = importlib.util.spec_from_file_location(
        "photo_lighting_evaluation", script
    )
    runner = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(runner)
    manifest, _ = cache_manifest(tmp_path)
    configuration = json.loads(manifest.read_text())
    configuration["configuration"]["geometry_model_sha256"] = {"fixture": "metadata"}
    manifest.write_text(json.dumps(configuration))
    sh_directory = tmp_path / "sh"
    correction_directory = tmp_path / "correction"
    sh_directory.mkdir()
    correction_directory.mkdir()
    metadata = {
        "training_sources": ["uvdoc-raw"],
        "pair_manifest_sha256": file_hash(manifest),
    }
    save_selected(
        sh_directory, RawRGBLightingNet(), metadata, 3, {"selection_score": 0.2}
    )
    correction_metadata = {
        **metadata,
        "sh_checkpoint_sha256": file_hash(sh_directory / "best.pt"),
    }
    save_selected(
        correction_directory,
        ROICorrectionNet(),
        correction_metadata,
        2,
        {"selection_score": 0.1},
    )
    output = tmp_path / "evaluation"
    report = runner.evaluate(
        manifest,
        sh_directory / "best.pt",
        correction_directory / "best.pt",
        output,
    )
    assert report["correction"]["capture_variants"] == 2
    assert report["correction"]["rejected_upstream"] == 1
    assert not report["protocol"]["ground_truth_in_model_inputs"]
    assert (output / "report.json").is_file()

    with pytest.raises(FileExistsError):
        runner.evaluate(
            manifest,
            sh_directory / "best.pt",
            correction_directory / "best.pt",
            output,
        )
