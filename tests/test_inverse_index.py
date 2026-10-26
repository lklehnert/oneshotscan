from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.data.io import write_json
from oneshotscan.markers.inverse_index import (
    DenseIndexDetector,
    INDEX_EXTENT_XY,
    evaluate_index_field,
    index_field_loss,
    load_index_checkpoint,
    nominal_index_targets,
    save_index_checkpoint,
    score_index_samples,
    train_inverse_index,
)
from oneshotscan.markers.model import DetectorConfig, TinyGridDetector


def config():
    return DetectorConfig(
        rows=2,
        cols=2,
        image_size=64,
        feature_channels=8,
        context_dilations=(1, 2),
        architecture="pyramid",
    )


def test_feature_extraction_preserves_forward_and_trunk_initialization():
    initial = TinyGridDetector(config()).eval()
    image = torch.rand(1, 3, 64, 64)
    feature = initial.forward_features(image)
    output = initial(image)
    inverse = DenseIndexDetector(config()).eval()
    inverse.initialize_trunk(initial)
    field = inverse(image)

    torch.testing.assert_close(output[0], initial.heatmap_head(feature), rtol=0, atol=0)
    torch.testing.assert_close(
        inverse.backbone.forward_features(image), feature, rtol=0, atol=0
    )
    assert field.shape == (1, 2, 16, 16)
    assert ((field > 0) & (field < 1)).all()
    assert all(
        not name.startswith("backbone.heatmap_head")
        for name, _ in inverse.named_parameters()
    )
    assert sum(parameter.numel() for parameter in inverse.parameters()) < 1_000_000

    with pytest.raises(ValueError, match="preserve trunk"):
        inverse.initialize_trunk(
            TinyGridDetector(replace(config(), feature_channels=16))
        )

    with pytest.raises(ValueError, match="raw-RGB pyramid"):
        DenseIndexDetector(replace(config(), reference_tokens=True))


def test_absolute_targets_are_xy_indices_and_exclude_adjusted_contour():
    expected = nominal_index_targets().numpy() * INDEX_EXTENT_XY

    assert expected.shape == (4845, 2)
    np.testing.assert_allclose(expected[0], [2, 2], atol=1e-5)
    np.testing.assert_allclose(expected[-1], [58, 86], atol=1e-5)
    np.testing.assert_allclose(expected[57], [2, 3], atol=1e-5)
    result = score_index_samples(nominal_index_targets().numpy(), np.ones(4845, bool))

    assert result["exact_rounded_indices"] == 4845
    assert result["linf_errors"].max() == 0


def test_linear_index_field_has_zero_absolute_and_increment_loss():
    # A field cell k represents image pixel (k + .5) * stride - .5.
    # For q = 8 + 48*u, the affine field (pixel - 8)/48 is exactly u.
    pixel_centers = (torch.arange(16).float() + 0.5) * 4 - 0.5
    pixel_y, pixel_x = torch.meshgrid(pixel_centers, pixel_centers, indexing="ij")
    affine_field = (torch.stack((pixel_x, pixel_y), dim=0) - 8) / 48
    field = affine_field[None].requires_grad_()
    xy = 8 + 48 * nominal_index_targets()[None]
    mask = torch.ones(1, 4845, dtype=torch.bool)
    loss, components = index_field_loss(field, xy, mask, 64)
    loss.backward()

    assert components["absolute_index"] < 1e-8
    assert components["local_increment"] < 1e-8
    assert torch.isfinite(field.grad).all()


def test_missing_queries_are_masked_and_head_and_trunk_receive_gradients():
    model = DenseIndexDetector(config())

    with torch.no_grad():
        model.index_head.weight[:, :-2].fill_(0.01)

    image = torch.rand(1, 3, 64, 64)
    xy = 8 + 48 * nominal_index_targets()[None]
    xy[0, 0] = torch.nan
    mask = torch.ones(1, 4845, dtype=torch.bool)
    loss, components = index_field_loss(model(image), xy, mask, 64)
    loss.backward()

    assert all(np.isfinite(value) for value in components.values())
    assert model.index_head.weight.grad.abs().sum() > 0
    assert model.backbone.fusion.conv.weight.grad.abs().sum() > 0

    with pytest.raises(ValueError, match="4,845"):
        index_field_loss(model(image), xy[:, :-1], mask[:, :-1], 64)


def test_checkpoint_has_separate_explicit_schema_and_strict_state(tmp_path):
    model = DenseIndexDetector(config()).eval()
    image = torch.rand(1, 3, 64, 64)
    path = tmp_path / "inverse.pt"
    save_index_checkpoint(path, model, {"purpose": "numerical contract only"})
    recovered, metadata = load_index_checkpoint(path)

    torch.testing.assert_close(recovered(image), model(image), rtol=0, atol=0)
    assert metadata["purpose"] == "numerical contract only"
    assert not (tmp_path / "inverse.tmp").exists()

    torch.save({"schema": "another-model"}, path)

    with pytest.raises(ValueError, match="explicit inverse-index"):
        load_index_checkpoint(path)


def test_unapproved_source_is_rejected_before_checkpoint_or_runtime(tmp_path):
    manifest = tmp_path / "manifest.json"
    # Manifest validation checks existence, but source rejection must happen
    # before attempting to decode this deliberately unreadable sample.
    (tmp_path / "unapproved.npz").touch()
    write_json(
        manifest,
        {
            "schema_version": 1,
            "samples": [
                {
                    "id": "numerical-negative-source-test",
                    "geometry_id": "negative-source",
                    "path": "unapproved.npz",
                    "split": "train",
                    "source_dataset": "synthetic-strip",
                }
            ],
        },
    )
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="restricted to Doc3D and UVDoc"):
        train_inverse_index(manifest, "nonexistent.pt", output)

    assert not output.exists()


def test_validation_applies_actual_degraded_pixels_without_training():
    from oneshotscan.markers.augmentation import fixed_validation_exposure

    class PixelSpy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.parameter = torch.nn.Parameter(torch.zeros(()))
            self.config = config()
            self.received = []

        def forward(self, image):
            self.received.append(image.detach().cpu().numpy())
            return torch.full((1, 2, 16, 16), 0.5, device=image.device)

    image = np.linspace(0, 1, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    sample = SimpleNamespace(
        pitch_xy=(8 + 48 * nominal_index_targets()).numpy(),
        pitch_mask=np.ones((4845, 2), dtype=bool),
    )

    class DatasetView:
        samples = [sample]

        def __len__(self):
            return len(self.samples)

    model = PixelSpy()
    original = image.copy()
    result = evaluate_index_field(model, DatasetView(), [image], degraded=True)
    received = model.received[0][0].transpose(1, 2, 0)

    np.testing.assert_array_equal(received, fixed_validation_exposure(image))
    np.testing.assert_array_equal(image, original)
    assert result["nodes"] == 4845
    assert "not inference inputs" in result["query_scope"]


def test_inverse_index_loss_backward_is_deterministic_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        model = DenseIndexDetector(config()).cuda()
        xy = 8 + 48 * nominal_index_targets(device="cuda")[None]
        mask = torch.ones(1, 4845, dtype=torch.bool, device="cuda")
        image = torch.rand(1, 3, 64, 64, device="cuda")
        loss, _ = index_field_loss(model(image), xy, mask, 64)
        loss.backward()

        assert torch.isfinite(model.index_head.weight.grad).all()
        assert model.index_head.weight.grad.abs().sum() > 0
    finally:
        torch.use_deterministic_algorithms(previous)
