import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.raw_v3_residual import data as residual_data
from research.raw_v3_residual.data import NativeTrainingCorpus, augment_training
from research.raw_v3_residual.experiment import (
    evaluate,
    fixed_errors,
    load_anchors,
    load_checkpoint,
    model_hash,
    prepare_anchors,
    residual_loss,
    save_checkpoint,
    sha256,
    train,
)
from research.raw_v3_residual.model import (
    NativeResidual,
    ResidualConfig,
    guard_proposal,
    material_chart,
    pixel_maps,
    predict_original,
    rectified_inputs,
    render_original,
    resize_map,
)
from oneshotscan.geometry.resample import bilinear_samples
from oneshotscan.pipeline.raw_scan import sample_grid


@pytest.fixture(autouse=True)
def portable_cpu_kernels():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with (
        torch.backends.mkldnn.flags(enabled=False),
        torch.backends.nnpack.flags(enabled=False),
    ):
        yield
    torch.set_num_threads(previous)


def chart(size=(9, 7), margin=0.8):
    return material_chart(1, size, device="cpu", dtype=torch.float32) * margin


def small_model():
    return NativeResidual(ResidualConfig(analysis_hw=(36, 28), grid_hw=(9, 7)))


def test_zero_head_is_exact_upsampled_anchor_and_native_endpoint_shape():
    model = NativeResidual()
    anchor = chart((45, 31))
    rgb = torch.rand(1, 3, 20, 16)
    with torch.inference_mode():
        output = model(rgb, anchor)
    assert output.shape == (1, 2, 89, 61)
    assert torch.equal(output, resize_map(anchor, (89, 61)))
    assert torch.equal(output[:, :, ::2, ::2], anchor)


def test_head_gradients_and_then_encoder_gradients_are_finite():
    model = small_model()
    anchor = chart((5, 4))
    rgb = torch.rand(1, 3, 36, 28)
    target = chart() + 0.005
    loss = residual_loss(model(rgb, anchor), target, anchor)
    loss.backward()
    assert model.head.weight.grad.abs().sum() > 0
    assert torch.isfinite(model.head.weight.grad).all()
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.head.weight.fill_(0.001)
    residual_loss(model(rgb, anchor), target, anchor).backward()
    gradient = model.encoder[0][0].weight.grad
    assert gradient.abs().sum() > 0 and torch.isfinite(gradient).all()
    assert not anchor.requires_grad


def test_rectified_rgb_endpoint_sampling_and_explicit_support():
    rgb = torch.rand(1, 3, 9, 7)
    anchor = chart(margin=1)
    inputs = rectified_inputs(rgb, anchor, (9, 7))
    assert inputs.shape == (1, 8, 9, 7)
    torch.testing.assert_close(inputs[:, :3], rgb)
    assert torch.equal(inputs[:, 3:5], anchor)
    assert inputs[:, 5].all()
    outside = anchor.clone()
    outside[:, 0, :, 0] = -1.5
    assert not rectified_inputs(rgb, outside, (9, 7))[:, 5, :, 0].any()


def test_actual_native_labels_keep_odd_nodes_and_zero_based_endpoints(monkeypatch):
    native = pixel_maps(chart((89, 61), margin=1)[0], (712, 488)).astype(np.float32)
    native[1, 1] += [1.25, 2.5]
    corpus = NativeTrainingCorpus.__new__(NativeTrainingCorpus)
    corpus.verified_path = lambda relative: Path(relative)
    monkeypatch.setattr(residual_data, "load_mat_array", lambda path, key: native)
    target = corpus.native_target({"geom_name": "synthetic"})
    recovered = pixel_maps(target, (712, 488))
    np.testing.assert_allclose(recovered, native, atol=3e-5)
    np.testing.assert_allclose(recovered[-1, -1], [487, 711])
    assert not np.allclose(recovered[1, 1], (recovered[0, 0] + recovered[2, 2]) / 2)


@pytest.mark.parametrize("shape", [(45, 31, 2), (89, 61, 3)])
def test_reject_non_native_supervision(monkeypatch, shape):
    corpus = NativeTrainingCorpus.__new__(NativeTrainingCorpus)
    corpus.verified_path = lambda relative: Path(relative)
    monkeypatch.setattr(residual_data, "load_mat_array", lambda *args: np.zeros(shape))
    with pytest.raises(ValueError, match="native89x61"):
        corpus.native_target({"geom_name": "wrong"})


@pytest.mark.parametrize("failure", ["nonfinite", "fold", "trust", "support"])
def test_guards_return_exact_anchor_for_unsafe_proposals(failure):
    anchor = pixel_maps(chart()[0], (100, 80))
    proposal = anchor.copy()
    if failure == "nonfinite":
        proposal[2, 2, 0] = np.nan
    elif failure == "fold":
        proposal[:, 3, 0] = proposal[:, 2, 0] - 1
    elif failure == "trust":
        proposal[..., 0] += 4
    else:
        anchor[..., 0] -= anchor[0, 0, 0] - 0.1
        proposal = anchor.copy()
        proposal[..., 0] -= 0.2
    result, reason = guard_proposal(anchor, proposal, (100, 80))
    assert reason
    assert np.array_equal(result, anchor)
    assert not np.shares_memory(result, anchor)


def test_safe_proposal_is_accepted_and_invalid_anchor_is_rejected():
    anchor = pixel_maps(chart()[0], (100, 80))
    proposal = anchor + [0.5, -0.5]
    result, reason = guard_proposal(anchor, proposal, (100, 80))
    assert reason is None and np.array_equal(result, proposal)
    with pytest.raises(ValueError, match="folded"):
        guard_proposal(anchor[:, ::-1], proposal, (100, 80))


def test_pixel_loss_zero_at_identity_and_unsupported_penalty():
    anchor = chart()
    assert residual_loss(anchor, anchor, anchor) == 0
    shifted = (anchor + 0.01).requires_grad_()
    loss = residual_loss(shifted, anchor, anchor)
    loss.backward()
    assert loss > 0 and torch.isfinite(shifted.grad).all()
    target = pixel_maps(anchor[0], (712, 488))
    wrong_chart, failure = fixed_errors(target[::-1, ::-1], target)
    assert failure is None and np.median(wrong_chart) > 100
    outside = target + [1000, 0]
    errors, failure = fixed_errors(outside, target)
    assert failure is None and np.all(errors == np.hypot(712, 488))


def test_all_dev_maps_are_saved_and_receipted_before_any_labels(tmp_path):
    model = small_model()
    anchor = chart((5, 4))[0]
    ids = ["first", "second"]
    calls = []

    class Corpus:
        development = [{"id": name} for name in ids]

        def rgb(self, record):
            calls.append(record["id"])
            return torch.zeros(3, 36, 28)

        def native_target(self, record):
            directory = tmp_path / "development-00000"
            receipt = json.loads((directory / "receipt.json").read_text())
            assert receipt["all_predictions_before_labels"]
            assert receipt["predictions_sha256"] == sha256(
                directory / "predictions.npz"
            )
            with np.load(directory / "predictions.npz", allow_pickle=False) as saved:
                assert saved["ids"].tolist() == ids
                assert len(saved["raw_xy"]) == 2
            assert calls == ids
            return resize_map(anchor[None], (9, 7))[0]

    report = evaluate(
        model, Corpus(), {key: anchor for key in ids}, tmp_path, 0, device="cpu"
    )
    assert report["candidate"]["median_px"] == 0
    assert report["raw_rejected"] == 0
    assert (
        evaluate(
            model, Corpus(), {key: anchor for key in ids}, tmp_path, 0, device="cpu"
        )
        == report
    )
    (tmp_path / "development-00000/predictions.npz").write_bytes(b"mutated")
    with pytest.raises(ValueError, match="evidence changed"):
        evaluate(
            model, Corpus(), {key: anchor for key in ids}, tmp_path, 0, device="cpu"
        )


def test_weights_only_checkpoint_resume_restores_rng_and_rejects_mutation(tmp_path):
    model = small_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    config = {"network": model.config.to_dict(), "source": "synthetic"}
    path = tmp_path / "step.pt"
    before = model_hash(model)
    save_checkpoint(path, model, optimizer, 25, config, {"step": 0, "score": 4.0})
    expected = torch.rand(4)
    with torch.no_grad():
        model.head.bias.add_(1)
    step, best = load_checkpoint(path, model, optimizer, config, device="cpu")
    assert step == 25 and best["step"] == 0
    assert model_hash(model) == before and torch.equal(torch.rand(4), expected)
    with pytest.raises(ValueError, match="identity"):
        load_checkpoint(path, model, optimizer, {"wrong": "config"}, device="cpu")
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_checkpoint(path, model, optimizer, config, device="cpu")


def test_raw_texture_output_uses_original_not_analysis():
    model = small_model()
    photo = np.random.default_rng(4).integers(0, 256, (100, 80, 3), dtype=np.uint8)
    anchor = pixel_maps(chart((5, 4))[0], photo.shape[:2])
    xy, diagnostic = predict_original(model, photo, anchor)
    assert diagnostic["fallback_reason"] is None
    rendered, support = render_original(photo, xy, (31, 23))
    u, v = np.meshgrid(np.linspace(0, 1, 23), np.linspace(0, 1, 31))
    query = sample_grid(xy, np.stack([u, v], axis=-1))
    expected, valid = bilinear_samples(photo.astype(np.float32) / 255, query)
    np.testing.assert_allclose(rendered, expected, atol=1e-7)
    assert np.array_equal(support, valid)


def test_augmentations_keep_shapes_and_finite_native_coordinates():
    rgb = torch.rand(2, 3, 36, 28)
    anchors = chart((5, 4)).expand(2, -1, -1, -1)
    targets = chart().expand(2, -1, -1, -1)
    augmented, perturbed, native = augment_training(rgb, anchors, targets)
    assert augmented.shape == rgb.shape and native.shape == targets.shape
    assert perturbed.shape == targets.shape
    assert (
        torch.isfinite(perturbed).all()
        and augmented.min() >= 0
        and augmented.max() <= 1
    )


def test_gpu_actions_do_not_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CPU"):
        prepare_anchors(None, None, None)
    with pytest.raises(RuntimeError, match="no CPU"):
        train(SimpleNamespace())


def test_unsafe_raw_proposal_receives_selection_penalty_despite_exact_fallback(
    tmp_path,
):
    class UnsafeModel(NativeResidual):
        def forward(self, rgb, anchor):
            return resize_map(anchor, self.config.grid_hw).flip(-1)

    model = UnsafeModel(ResidualConfig(analysis_hw=(36, 28), grid_hw=(9, 7)))
    anchor = chart()[0]
    corpus = SimpleNamespace(
        development=[{"id": "synthetic"}],
        rgb=lambda record: torch.zeros(3, 36, 28),
        native_target=lambda record: anchor,
    )
    result = evaluate(model, corpus, {"synthetic": anchor}, tmp_path, 0, device="cpu")
    assert result["raw_rejected"] == 1
    assert result["candidate"]["median_px"] == 0
    assert result["selection_score"] == np.hypot(712, 488)


def test_partial_evaluation_evidence_is_preserved_on_retry(tmp_path):
    directory = tmp_path / "development-00000"
    directory.mkdir()
    (directory / "partial.txt").write_text("interrupted evidence")
    anchor = chart()[0]
    corpus = SimpleNamespace(
        development=[{"id": "synthetic"}],
        rgb=lambda record: torch.zeros(3, 36, 28),
        native_target=lambda record: anchor,
    )
    evaluate(small_model(), corpus, {"synthetic": anchor}, tmp_path, 0, device="cpu")
    preserved = list(tmp_path.glob("development-00000.interrupted-*"))
    assert len(preserved) == 1
    assert (preserved[0] / "partial.txt").read_text() == "interrupted evidence"


def test_anchor_cache_requires_pinned_identity_and_hash(tmp_path):
    corpus = SimpleNamespace(
        manifest_sha256="expected", manifest={"selection_sha256": "fixed"}
    )
    (tmp_path / "receipt.json").write_text(json.dumps({"manifest_sha256": "changed"}))
    with pytest.raises(ValueError, match="source identity"):
        load_anchors(corpus, tmp_path)
