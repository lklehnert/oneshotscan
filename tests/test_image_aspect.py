import inspect

import numpy as np
import pytest
import torch

from oneshotscan.aspect.data import (
    boundary_from_mask,
    cut_material_subpage,
    oriented_material_ratio,
)
from oneshotscan.aspect.image import (
    ImageAspectConfig,
    ImageAspectNet,
    load_image_aspect_checkpoint,
    predict_image_aspect,
    prepare_aspect_inputs,
    save_image_aspect_checkpoint,
)
from oneshotscan.deployment.runtime import StageInputs, export_stage


def plane_fixture():
    row, column = np.meshgrid(np.arange(90), np.arange(100), indexing="ij")
    uv = np.stack(((column - 20) / 60, (row - 15) / 60), -1)
    mask = (uv.min(-1) >= 0) & (uv.max(-1) <= 1)
    image = np.full((90, 100, 3), 0.3, dtype=np.float32)
    image[mask] = np.array([0.7, 0.8, 0.9])
    y, x = np.meshgrid(np.linspace(15, 75, 21), np.linspace(20, 80, 17), indexing="ij")
    xy = np.stack((x, y), -1).astype(np.float32)
    xyz = np.stack(((x - 20) / 60, 2 * (y - 15) / 60, x * 0), -1).astype(np.float32)
    return image, mask, uv.astype(np.float32), xy, xyz


def test_photo_only_aspect_inputs_are_background_independent_and_contain_no_camera(
    tmp_path,
):
    image, mask, _, _, _ = plane_fixture()
    boundary = boundary_from_mask(mask)
    values = prepare_aspect_inputs(image, boundary, input_size=128)
    changed = image.copy()
    changed[~mask] = 1 - changed[~mask]
    other = prepare_aspect_inputs(changed, boundary, input_size=128)

    for actual, expected in zip(values, other, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    model = ImageAspectNet(ImageAspectConfig(input_size=128, width=8)).eval()
    assert list(inspect.signature(model.forward).parameters) == [
        "foreground_rgb",
        "foreground_mask",
        "boundary_features",
    ]
    result = predict_image_aspect(model, image, boundary)
    assert result["width_over_height"] == pytest.approx(1)
    assert result["physical_size_mm"] is None
    assert not result["camera_intrinsics_used"]
    assert "heatmap" not in result["inference_inputs"]
    path = tmp_path / "aspect.pt"
    save_image_aspect_checkpoint(path, model, {"role": "numerical contract"})
    recovered, _ = load_image_aspect_checkpoint(path)

    with torch.no_grad():
        expected = model(*(value[None] for value in values))
        actual = recovered(*(value[None] for value in values))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    torch.save({"schema": "oneshotscan-calibrated-aspect-v1"}, path)

    with pytest.raises(ValueError, match="calibrated models are incompatible"):
        load_image_aspect_checkpoint(path)


def test_material_cropping_changes_true_proportions_without_stretching_pixels():
    image, mask, uv, xy, xyz = plane_fixture()
    original = image.copy()
    cut, inside, cropped_xy, cropped_xyz = cut_material_subpage(
        image,
        mask,
        xy,
        xyz,
        uv,
        np.random.default_rng(13),
        desired_ratio=1.5,
    )
    assert oriented_material_ratio(cropped_xy, cropped_xyz) == pytest.approx(
        1.5, rel=1e-5
    )
    np.testing.assert_array_equal(cut[inside], image[inside])
    np.testing.assert_array_equal(image, original)
    assert inside.sum() < mask.sum()
    assert not (inside & ~mask).any()
    rotated_xy = np.stack((cropped_xy[..., 1], 99 - cropped_xy[..., 0]), -1)
    assert oriented_material_ratio(rotated_xy, cropped_xyz) == pytest.approx(
        1 / 1.5, rel=1e-5
    )


def test_foreground_aspect_uses_both_encoders_and_exports(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = ImageAspectNet(ImageAspectConfig(input_size=128, width=8)).eval()
    image, mask, _, _, _ = plane_fixture()
    values = tuple(
        value[None]
        for value in prepare_aspect_inputs(
            image, boundary_from_mask(mask), input_size=128
        )
    )

    with torch.no_grad():
        model.head[-1].weight.fill_(0.01)

    model(*values).sum().backward()

    for component in (model.image_encoder, model.boundary_encoder):
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in component.parameters()
        )
        assert sum(float(p.grad.abs().sum()) for p in component.parameters()) > 0

    report = export_stage(
        StageInputs(
            "image-aspect",
            model,
            values,
            ("foreground", "mask", "boundary"),
            ("log_ratio",),
        ),
        tmp_path / "aspect.onnx",
    )
    assert report["parity"]["result"] == "pass"
    assert not report["phone_delegate_validated"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_image_aspect_backward_preserves_deterministic_contract(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")

    model = ImageAspectNet(ImageAspectConfig(input_size=128, width=8)).to(device)
    rgb = torch.rand(2, 3, 128, 128, device=device)
    mask = torch.ones(2, 1, 128, 128, device=device)
    features = torch.zeros(2, 65, device=device)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    try:
        loss = (model(rgb, mask, features) - 0.3).square().mean()
        loss.backward()
    finally:
        torch.use_deterministic_algorithms(previous)

    assert torch.isfinite(loss)
    assert model.head[-1].weight.grad.abs().sum() > 0
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_aspect_rejections_contribute_the_worst_supported_ratio_error():
    from oneshotscan.aspect.image_training import summarize_aspect

    records = [
        {
            "variant": variant,
            "rejected": False,
            "relative_error": 0.1,
            "observed_bbox_relative_error": 0.3,
        }
        for variant in (0, 1)
    ]
    records.append(
        {
            "variant": 2,
            "rejected": True,
            "relative_error": 24.0,
            "observed_bbox_relative_error": 24.0,
        }
    )
    metrics = summarize_aspect(records)
    assert metrics["all"]["samples"] == 3
    assert metrics["all"]["rejected"] == 1
    assert metrics["all"]["p95_relative_error"] > 20
    assert metrics["full_pages"]["samples"] == 1
    assert metrics["material_subpages"]["samples"] == 2
    assert metrics["capture_inputs"] == ["unmarked RGB photograph"]


def test_capture_letterboxing_recovers_photograph_proportions_and_label_frame():
    from oneshotscan.data.capture_rgb import letterbox_sample

    row, column = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    sample = {
        "blank": np.full((64, 64, 3), 123, dtype=np.uint8),
        "visible": np.ones((64, 64), dtype=bool),
        "material_uv": np.stack((column / 63, row / 63), -1).astype(np.float32),
        "xy": np.array([[[0, 0], [63, 0]], [[0, 63], [63, 63]]], dtype=np.float32),
        "xyz": np.zeros((2, 2, 3)),
    }
    restored = letterbox_sample(sample, (1920, 1080), (64, 64))
    assert restored["visible"].shape == (64, 64)
    assert not restored["visible"][:, :14].any()
    assert restored["visible"][:, 14:50].all()
    np.testing.assert_allclose(
        restored["xy"], (sample["xy"] + 0.5) * [36 / 64, 1] - 0.5 + [14, 0]
    )
    np.testing.assert_array_equal(restored["xyz"], sample["xyz"])
    np.testing.assert_array_equal(sample["visible"], True)


def test_rejected_short_batches_are_bounded_and_recorded_without_dropping_valid_data():
    from oneshotscan.aspect.image_training import next_aspect_batch
    from oneshotscan.data.training_state import BatchOrder

    class Pages:
        calls = 0

        def __getitem__(self, index):
            self.calls += 1

            if self.calls <= 2:
                return {
                    "id": str(self.calls),
                    "rejected": True,
                    "reason": "bad augmentation",
                }

            return {"id": "accepted", "rejected": False, "value": torch.ones(1)}

    batch, rejected = next_aspect_batch(Pages(), BatchOrder(1, 1, 17))
    assert batch["id"] == ["accepted"]
    assert len(rejected) == 2

    with pytest.raises(RuntimeError, match="after 1 attempts"):
        next_aspect_batch(Pages(), BatchOrder(1, 1, 17), maximum_attempts=1)
