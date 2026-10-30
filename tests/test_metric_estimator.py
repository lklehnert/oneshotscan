import json

import numpy as np
import pytest


torch = pytest.importorskip("torch")

from oneshotscan.data.rgb_data import SCHEMA, file_hash
from oneshotscan.geometry.metric_data import (
    MetricTrainingPages,
    inverse_material_log_metric,
    metric_training_example,
)
from oneshotscan.geometry.metric_estimator import (
    MetricEstimator,
    metric_estimation_loss,
)


def unit_grid(shape):
    y, x = np.meshgrid(
        np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij"
    )
    return np.stack((x, y), axis=-1)


@pytest.mark.parametrize("aspect", [0.4, 0.7, 1.0, 1.8])
def test_planar_metric_targets_have_correct_pixel_units(aspect):
    material = unit_grid((97, 65))
    coefficients, valid = inverse_material_log_metric(
        material, np.ones((97, 65)), aspect
    )
    expected = np.log(aspect * 96 / 64)
    np.testing.assert_allclose(coefficients[valid, 0], expected, atol=1e-6)
    np.testing.assert_allclose(coefficients[valid, 1], 0, atol=1e-10)
    assert not valid[:2].any()
    assert not valid[-2:].any()
    assert valid[2:-2, 2:-2].all()


def test_metric_target_rotates_covariantly_with_image():
    material = unit_grid((97, 65))
    first, supported = inverse_material_log_metric(material, np.ones((97, 65)), 0.7)
    rotated, valid = inverse_material_log_metric(
        np.rot90(material).copy(), np.ones((65, 97)), 0.7
    )
    expected = np.rot90(first).copy()
    expected *= -1
    np.testing.assert_allclose(rotated[valid], expected[valid], atol=1e-6)
    np.testing.assert_array_equal(valid, np.rot90(supported))


def test_metric_is_invariant_to_rigid_material_coordinate_changes():
    material = unit_grid((61, 53))
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    first, valid = inverse_material_log_metric(material, np.ones((61, 53)), 1.0)
    second, _ = inverse_material_log_metric(
        material @ rotation.T + [0.2, 1.7], np.ones((61, 53)), 1.0
    )
    np.testing.assert_allclose(first[valid], second[valid], atol=1e-6)


def test_singular_or_unsupported_target_regions_are_explicit():
    material = unit_grid((41, 33))
    material[:, 15:20, 0] = 0.5
    support = np.ones((41, 33))
    support[10:15, 3:7] = 0
    coefficients, valid = inverse_material_log_metric(material, support, 0.7)
    assert not valid[10:15, 3:7].any()
    assert not valid[:, 16:19].any()
    assert np.isfinite(coefficients).all()
    np.testing.assert_array_equal(coefficients[~valid], 0)


@pytest.mark.parametrize("aspect", [0, -1, np.nan, 21])
def test_bad_metric_target_aspect_rejected(aspect):
    with pytest.raises(ValueError):
        inverse_material_log_metric(unit_grid((11, 9)), np.ones((11, 9)), aspect)


def write_training_fixture(tmp_path):
    entries = []
    material = unit_grid((64, 64)).astype(np.float32)
    nodes = unit_grid((9, 7))
    xyz = np.concatenate((nodes * [0.7, 1], np.zeros((9, 7, 1))), axis=-1)

    for index in range(3):
        path = tmp_path / f"sample-{index}.npz"
        np.savez_compressed(
            path,
            rgb=np.full((64, 64, 3), 150 + index, dtype=np.uint8),
            material_uv=material,
            visible=np.ones((64, 64), dtype=bool),
            xy=(nodes * 63).astype(np.float32),
            xyz=xyz.astype(np.float32),
        )
        entries.append(
            {
                "id": f"sample-{index}",
                "geometry_id": f"geometry-{index}",
                "source_dataset": "doc3d",
                "split": "train" if index < 2 else "validation",
                "path": path.name,
                "sha256": file_hash(path),
            }
        )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "input_hw": [64, 64],
                "training_sources": ["doc3d"],
                "samples": entries,
                "textures": [],
            }
        )
    )
    return manifest


def test_lazy_metric_pages_are_training_only_and_checksum_verified(tmp_path):
    manifest = write_training_fixture(tmp_path)
    pages = MetricTrainingPages(manifest, cache_capacity=1)
    assert [entry["id"] for entry in pages.entries] == ["sample-0", "sample-1"]
    assert not pages.samples.verified
    first = pages.samples[0]
    assert pages.samples[0] is first
    pages.samples[1]
    assert len(pages.samples.cached) == 1
    (tmp_path / "sample-0.npz").write_bytes(b"changed")

    with pytest.raises(ValueError, match="checksum"):
        pages.samples[0]


@pytest.mark.parametrize(
    "identifiers", [["sample-2"], ["missing"], [], ["sample-0"] * 2]
)
def test_validation_or_invalid_selected_ids_rejected(tmp_path, identifiers):
    manifest = write_training_fixture(tmp_path)

    with pytest.raises(ValueError):
        MetricTrainingPages(manifest, identifiers=identifiers)


def test_real_generic_composition_and_fixed_training_targets(tmp_path):
    manifest = write_training_fixture(tmp_path)
    pages = MetricTrainingPages(manifest)
    state = json.dumps(pages.rng.bit_generator.state, sort_keys=True)
    first = metric_training_example(pages, 0, input_size=48, fixed_seed=1103)
    second = metric_training_example(pages, 0, input_size=48, fixed_seed=1103)
    assert json.dumps(pages.rng.bit_generator.state, sort_keys=True) == state
    assert first["image"].shape == (3, 48, 48)
    assert first["metric_supported"].sum() > 100

    for name in ("image", "log_metric", "foreground", "metric_supported"):
        np.testing.assert_array_equal(first[name], second[name])


def training_targets(prediction):
    shape = prediction["log_metric"].shape
    return {
        "log_metric": torch.full(shape, 0.17, device=prediction["log_metric"].device),
        "foreground": torch.ones_like(prediction["foreground_logits"]),
        "metric_supported": torch.ones_like(prediction["foreground_logits"]),
    }


@pytest.mark.parametrize("shape", [(1, 3, 64, 80), (2, 3, 65, 73)])
def test_metric_model_outputs_and_all_branches_receive_gradients(shape):
    torch.manual_seed(1109)
    model = MetricEstimator(base_channels=8)
    prediction = model(torch.rand(shape))
    assert prediction["log_metric"].shape == (shape[0], 2, *shape[-2:])
    assert prediction["foreground_logits"].shape == (shape[0], 1, *shape[-2:])
    loss, terms = metric_estimation_loss(prediction, training_targets(prediction))
    assert torch.isfinite(loss)
    loss.backward()
    assert set(terms) == {
        "metric",
        "metric_gradient",
        "foreground_bce",
        "foreground_dice",
    }

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("width", [0, 7, 9, -8, 8.0])
def test_invalid_metric_model_width_rejected(width):
    with pytest.raises(ValueError):
        MetricEstimator(width)


def test_unsupported_metric_batch_rejected():
    prediction = MetricEstimator(8)(torch.rand(1, 3, 32, 32))
    target = training_targets(prediction)
    target["metric_supported"].zero_()

    with pytest.raises(ValueError, match="supported"):
        metric_estimation_loss(prediction, target)


def test_metric_checkpoint_and_trace_replay(tmp_path):
    model = MetricEstimator(8).eval()
    image = torch.rand(1, 3, 48, 64)
    path = tmp_path / "metric.pt"
    torch.save(model.state_dict(), path)
    restored = MetricEstimator(8).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))

    with torch.inference_mode():
        expected = model(image)
        actual = restored(image)
        traced = torch.jit.trace(model, image, strict=False)(image)

    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
        torch.testing.assert_close(traced[name], expected[name], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
def test_cuda_metric_forward_gradient_and_cpu_agreement():
    torch.manual_seed(1117)
    cpu = MetricEstimator(8).eval()
    gpu = MetricEstimator(8).cuda().eval()
    gpu.load_state_dict(cpu.state_dict())
    image = torch.rand(1, 3, 64, 80)

    with torch.no_grad():
        expected = cpu(image)

    prediction = gpu(image.cuda())

    for name in expected:
        torch.testing.assert_close(
            prediction[name].cpu(), expected[name], atol=2e-4, rtol=2e-4
        )

    loss, _ = metric_estimation_loss(prediction, training_targets(prediction))
    loss.backward()
    assert all(parameter.grad is not None for parameter in gpu.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in gpu.parameters())
