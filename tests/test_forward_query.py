from dataclasses import replace

import numpy as np
import pytest
import torch

from oneshotscan.geometry.cloud import bilinear_design, regularize_cloud
from oneshotscan.geometry.forward_query import (
    ForwardQueryConfig,
    ImageToPaperNet,
    load_forward_checkpoint,
    save_forward_checkpoint,
)


def small_model():
    config = ForwardQueryConfig(
        input_size=128, boundary_latent=8, image_latent=32, hidden=16, fourier_bands=2
    )
    return ImageToPaperNet(config)


def test_forward_direction_output_range_encoder_gradients_and_cached_queries(tmp_path):
    torch.manual_seed(137)
    model = small_model()
    rgb = torch.rand(2, 3, 128, 128)
    mask = torch.zeros(2, 1, 128, 128)
    mask[:, :, 12:115, 9:118] = 1
    queries = torch.rand(2, 37, 2)
    uv, shape = model(rgb, mask, queries)
    loss = (uv - (0.85 * queries + 0.05)).square().mean() + shape.square().mean()
    loss.backward()

    for component in (model.boundary_encoder, model.image_encoder, model.decoder):
        assert sum(float(p.grad.abs().sum()) for p in component.parameters()) > 0
        assert all(torch.isfinite(p.grad).all() for p in component.parameters())

    assert ((uv >= 0) & (uv <= 1)).all()
    calls = []
    handle = model.image_encoder.register_forward_hook(lambda *args: calls.append(1))
    model.eval()

    with torch.no_grad():
        chunked = model.query_chunks(rgb, mask, queries, chunk_size=7)

    handle.remove()
    assert len(calls) == 1

    with torch.no_grad():
        direct = model(rgb, mask, queries)
        changed = model.encode(torch.where(mask.bool(), rgb, 1 - rgb), mask)
        original = model.encode(rgb, mask)

    for actual, expected in zip(chunked, direct, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-5)

    for actual, expected in zip(changed, original, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    path = tmp_path / "forward.pt"
    save_forward_checkpoint(path, model, {"direction": "image-to-paper"})
    recovered, metadata = load_forward_checkpoint(path)
    assert metadata["direction"] == "image-to-paper"

    with torch.no_grad():
        for actual, expected in zip(recovered(rgb, mask, queries), direct, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match="dimensions"):
        replace(model.config, image_latent=4)

    with pytest.raises(ValueError, match="IMAGE queries"):
        model(rgb, mask, queries + 2)


def test_classical_cloud_fit_reproduces_affine_map_including_all_edges():
    rng = np.random.default_rng(17)
    uv = rng.random((1200, 2))
    edge = np.linspace(0, 1, 40)
    uv = np.concatenate(
        (
            uv,
            np.stack((edge, edge * 0), -1),
            np.stack((edge, edge * 0 + 1), -1),
            np.stack((edge * 0, edge), -1),
            np.stack((edge * 0 + 1, edge), -1),
        )
    )
    xy = uv * [0.7, 0.8] + [0.12, 0.08]
    shape = np.column_stack((uv - 0.5, np.zeros(len(uv))))
    fitted = regularize_cloud(xy, uv, shape, grid_hw=(17, 13), smoothing=0.1)
    design = bilinear_design(uv, (17, 13))
    actual = design @ fitted["xy_unit"].reshape(-1, 2)

    np.testing.assert_allclose(actual, xy, atol=2e-6)
    assert fitted["diagnostics"]["fit_residual_unit_p95"] < 2e-6
    assert not fitted["diagnostics"]["annotation_inputs"]
    assert fitted["xy_unit"].shape == (17, 13, 2)

    with pytest.raises(ValueError, match="unit-square"):
        bilinear_design(uv + 1, (17, 13))


def test_classical_regularization_reduces_noisy_cloud_error():
    rng = np.random.default_rng(157)
    uv = rng.random((3000, 2))
    truth = uv * [0.7, 0.8] + [0.12, 0.08]
    noisy = truth + rng.normal(0, 0.01, truth.shape)
    shape = np.column_stack((uv, np.zeros(len(uv))))
    fitted = regularize_cloud(noisy, uv, shape, grid_hw=(13, 11), smoothing=0.3)
    mapped = bilinear_design(uv, (13, 11)) @ fitted["xy_unit"].reshape(-1, 2)
    assert np.mean(np.square(mapped - truth)) < 0.2 * np.mean(np.square(noisy - truth))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_forward_supervision_is_deterministic_and_trains_both_encoders(device):
    from oneshotscan.geometry.forward_training import (
        forward_training_loss,
        training_queries,
    )
    from oneshotscan.geometry.latent_query import material_queries

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    torch.manual_seed(23)
    model = small_model().to(device)
    uv = material_queries((128, 128)).reshape(1, 128, 128, 2)
    shape = torch.cat((uv - 0.5, uv[..., :1] * 0), -1)
    batch = {
        "image": torch.rand(1, 3, 128, 128),
        "mask": torch.ones(1, 1, 128, 128, dtype=torch.bool),
        "label_support": torch.ones(1, 1, 128, 128, dtype=torch.bool),
        "material_uv": uv.permute(0, 3, 1, 2),
        "canonical_xyz": shape,
    }
    queries = training_queries(batch, 53, generator=torch.Generator().manual_seed(31))
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        loss, metrics = forward_training_loss(model, batch, queries, device=device)
        loss.backward()
    finally:
        torch.use_deterministic_algorithms(previous)

    assert torch.isfinite(loss)
    assert all(value >= 0 for value in metrics.values())

    for component in (model.boundary_encoder, model.image_encoder, model.decoder):
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in component.parameters()
        )
        assert sum(float(p.grad.abs().sum()) for p in component.parameters()) > 0


def test_boundary_sampling_covers_curves_without_annotation_or_aspect_inputs():
    from oneshotscan.geometry.forward_inference import boundary_queries

    mask = np.zeros((64, 80), dtype=bool)
    mask[8:56, 10:70] = True
    mask[3:10, 30:45] = True
    queries = boundary_queries(mask, 256)
    pixels = np.rint(queries * [79, 63]).astype(int)
    assert mask[pixels[:, 1], pixels[:, 0]].all()
    assert pixels[:, 1].min() == 3
    assert pixels[:, 0].min() == 10
    assert pixels[:, 0].max() == 69
    assert pixels[:, 1].max() == 55

    with pytest.raises(ValueError, match="no boundary"):
        boundary_queries(np.zeros_like(mask))


def test_forward_predictor_uses_one_encoder_pass_and_no_background_pixels(
    tmp_path, monkeypatch
):
    from oneshotscan.geometry.forward_inference import ForwardQueryPredictor
    from oneshotscan.roi.model import ForegroundROINet, ROIConfig, save_roi_checkpoint

    query = small_model()
    roi = ForegroundROINet(ROIConfig(input_size=128, width=8))
    metadata = {"training_sources": ["uvdoc-raw"], "manifest_sha256": "contract-only"}
    save_forward_checkpoint(tmp_path / "query.pt", query, metadata)
    save_roi_checkpoint(tmp_path / "roi.pt", roi, metadata)
    predictor = ForwardQueryPredictor(
        tmp_path / "query.pt",
        tmp_path / "roi.pt",
        query_count=1024,
        grid_hw=(13, 11),
        smoothing=0.3,
    )
    rgb = np.random.default_rng(71).random((80, 100, 3), dtype=np.float32)
    mask = np.zeros((80, 100), dtype=bool)
    mask[8:72, 12:88] = True
    from oneshotscan.geometry.compact_grid import transform_points
    from oneshotscan.roi.model import predict_roi

    queried = []
    original_query = predictor.model.query_chunks

    def capture_queries(image, foreground, image_xy):
        paper_uv, shape = original_query(image, foreground, image_xy)
        queried.append((image_xy[0].cpu().numpy(), paper_uv[0].cpu().numpy()))
        return paper_uv, shape

    monkeypatch.setattr(predictor.model, "query_chunks", capture_queries)
    image_calls = []
    boundary_calls = []
    handles = [
        predictor.model.image_encoder.register_forward_hook(
            lambda *args: image_calls.append(1)
        ),
        predictor.model.boundary_encoder.register_forward_hook(
            lambda *args: boundary_calls.append(1)
        ),
    ]
    roi_prediction = predict_roi(predictor.roi, rgb, {"mask": mask})
    first = predictor.predict(rgb, {"mask": mask}, roi_prediction=roi_prediction)

    for handle in handles:
        handle.remove()

    assert len(image_calls) == len(boundary_calls) == len(queried) == 1
    image_xy, paper_uv = queried[0]
    np.testing.assert_array_equal(
        first["image_query_xy"],
        transform_points(image_xy, roi_prediction["foreground"].unit_to_photo),
    )
    np.testing.assert_array_equal(first["predicted_paper_uv"], paper_uv)
    assert first["image_query_xy"].shape == (1024 + 256, 2)
    assert first["xy"].shape == (13, 11, 2)
    assert np.unique(image_xy[:1024, 0]).size > 500
    assert first["diagnostics"]["sampling_seed"] == 131
    assert first["diagnostics"]["roi_sampling_fraction"] == 0.75
    assert first["diagnostics"]["uniform_sampling_fraction"] == 0.25
    changed = rgb.copy()
    changed[~mask] = 1 - changed[~mask]
    second = predictor.predict(changed, {"mask": mask})

    for key in (
        "xy",
        "shape_canonical",
        "roi_heatmap",
        "image_query_xy",
        "predicted_paper_uv",
    ):
        np.testing.assert_array_equal(first[key], second[key])

    assert first["diagnostics"]["query_direction"] == "IMAGE xy to PAPER uv"
    assert not first["diagnostics"]["ground_truth_used"]
    assert first["diagnostics"]["foreground_roi_inside_positive"]
    assert first["diagnostics"]["foreground_roi_outside_zero"]
