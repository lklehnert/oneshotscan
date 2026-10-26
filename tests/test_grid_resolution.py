from types import SimpleNamespace

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oneshotscan.geometry.compact_grid import (
    CompactGridConfig,
    CompactGridNet,
    CompactGridPredictor,
    GRID_HW,
    SCHEMA,
    compact_grid_loss,
    load_compact_grid,
    prepare_page,
    transform_points,
)
from oneshotscan.geometry.compact_grid_training import GridPages


def photo_fixture():
    y, x = np.mgrid[:320, :320]
    image = np.stack((x / 319, y / 319, (x % 2) * 0.8), axis=-1).astype(np.float32)
    boundary = {
        "mask": np.ones((320, 320), dtype=bool),
        "corners_xy": np.array([[0, 0], [319, 0], [319, 319], [0, 319]], np.float32),
    }
    row, column = np.meshgrid(
        np.linspace(0, 319, 89), np.linspace(0, 319, 61), indexing="ij"
    )
    xy = np.stack((column, row), axis=-1)
    xyz = np.stack((column / 319, row / 319, np.zeros_like(row)), axis=-1)
    return image, boundary, xy, xyz


def test_full_composition_resolution_preserves_pixels_and_photo_coordinates():
    image, boundary, xy, _ = photo_fixture()
    original = image.copy()
    prepared, homography = prepare_page(image, boundary, input_size=320)
    smaller, original_homography = prepare_page(image, boundary)

    np.testing.assert_array_equal(prepared[..., :3], image)
    np.testing.assert_array_equal(prepared[..., 3], np.ones((320, 320)))
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(homography, original_homography)
    recovered = transform_points(
        transform_points(xy, np.linalg.inv(homography)), homography
    )
    np.testing.assert_allclose(recovered, xy, atol=1e-6)
    assert smaller.shape == (256, 256, 4)


@pytest.mark.parametrize("size", [0, 127, 129, 321, 528, 320.0, True])
def test_invalid_resolution_is_rejected_before_preparing_pixels(size):
    with pytest.raises(ValueError, match="multiple of 16"):
        CompactGridConfig(input_size=size)

    with pytest.raises(ValueError, match="multiple of 16"):
        prepare_page(None, None, input_size=size)


def test_checkpoint_resolution_controls_preprocessing_and_forward(tmp_path):
    torch.manual_seed(53)
    config = CompactGridConfig(width=8, detail=True, input_size=320)
    model = CompactGridNet(config).eval()
    path = tmp_path / "grid.pt"
    torch.save(
        {
            "schema": SCHEMA,
            "config": config.to_dict(),
            "state_dict": model.state_dict(),
            "metadata": {"role": "unit contract"},
        },
        path,
    )
    recovered, _ = load_compact_grid(path)
    image, boundary, _, _ = photo_fixture()
    prepared, homography = prepare_page(image, boundary, input_size=320)
    tensor = torch.from_numpy(prepared.transpose(2, 0, 1).copy())[None]

    with torch.no_grad():
        expected_xy, expected_xyz = recovered(tensor)

    result = CompactGridPredictor(path).predict(image, boundary, 0.7)
    expected_xy = transform_points(
        expected_xy[0].numpy().transpose(1, 2, 0), homography
    )
    np.testing.assert_array_equal(result["xy"], expected_xy)
    np.testing.assert_array_equal(
        result["shape_canonical"], expected_xyz[0].numpy().transpose(1, 2, 0)
    )
    assert recovered.config.input_size == 320
    assert recovered.detail_coordinates.shape == (1, 2, 80, 80)
    assert sum(p.numel() for p in recovered.parameters()) == sum(
        p.numel()
        for p in CompactGridNet(CompactGridConfig(width=8, detail=True)).parameters()
    )

    with pytest.raises(ValueError, match="configured size"):
        recovered(torch.zeros(1, 4, 256, 256))


def test_training_and_validation_use_the_same_resolution_and_label_units(monkeypatch):
    image, boundary, xy, xyz = photo_fixture()
    pages = SimpleNamespace(
        entries=[{"id": "numeric-contract"}],
        samples=[{"xyz": xyz}],
        composition=lambda index: (image, boundary["mask"], xy),
    )
    boundary_model = SimpleNamespace(
        to=lambda device: SimpleNamespace(eval=lambda: None)
    )
    monkeypatch.setattr(
        "oneshotscan.geometry.compact_grid_training.RGBPages", lambda *a, **kw: pages
    )
    monkeypatch.setattr(
        "oneshotscan.geometry.compact_grid_training.load_boundary_checkpoint",
        lambda path: (boundary_model, {}),
    )
    monkeypatch.setattr(
        "oneshotscan.geometry.compact_grid_training.predict_boundary",
        lambda model, rgb: boundary,
    )
    training = GridPages("unused", "train", input_size=320)
    validation = GridPages(
        "unused", "validation", boundary_checkpoint="unused.pt", input_size=320
    )
    actual = validation[0]
    expected = training.item(image, boundary, xy, xyz)

    assert actual["image"].shape == (4, 320, 320)
    assert actual["xy"].shape == (2, *GRID_HW)
    assert validation.rejections == []

    for key in ("image", "xy", "source_xy", "homography"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_configured_resolution_loss_backpropagates_on_cpu():
    model = CompactGridNet(CompactGridConfig(width=8, detail=True, input_size=320))
    prediction = model(torch.rand(2, 4, 320, 320))
    target_xy = model.nominal.expand(2, -1, -1, -1) + 0.02
    target_xyz = torch.full_like(prediction[1], 0.1)
    loss, _ = compact_grid_loss(prediction, target_xy, target_xyz)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.xy_head.weight.grad.abs().sum() > 0
    assert model.shape_head.weight.grad.abs().sum() > 0


def test_configured_resolution_export_preserves_nonconstant_outputs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from oneshotscan.deployment.runtime import StageInputs, export_stage

    torch.manual_seed(53)
    model = CompactGridNet(
        CompactGridConfig(width=8, detail=True, input_size=320)
    ).eval()

    with torch.no_grad():
        model.xy_head.weight.normal_(0, 0.01)
        model.shape_head.weight.normal_(0, 0.01)

    stage = StageInputs(
        "grid320",
        model,
        (torch.rand(1, 4, 320, 320),),
        ("page_rgb_mask",),
        ("xy", "shape"),
    )
    report = export_stage(stage, tmp_path / "grid320.onnx")

    assert report["parity"]["result"] == "pass"
    assert report["parity"]["atol"] == 2e-4
    assert report["bytes"] > 0
